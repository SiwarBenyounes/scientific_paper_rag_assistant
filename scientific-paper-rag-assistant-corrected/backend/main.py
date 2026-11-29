"""FastAPI backend for Scientific Paper RAG Ingestion, Management, and Grounded Q&A."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
import uuid

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.config import (
    Settings,
    get_settings,
    RAG_CHUNK_SIZE,
    RAG_CHUNK_OVERLAP,
    RAG_INCLUDE_REFERENCES,
)
from backend.core.groq_client import GroqGenerator
from backend.core.local_embedder import SentenceTransformerEmbedder
from backend.core.pdf_parser import ScientificPDFParser
from backend.core.rag_pipeline import ScientificRAGPipeline
from backend.core.retriever import HybridRetriever
from backend.schemas.rag import (
    ConfirmPaperIngestRequest,
    DeletePaperResponse,
    HealthResponse,
    IngestResponse,
    PaperPreviewChunk,
    PaperPreviewResponse,
    PaperListResponse,
    PaperSummary,
    QueryRequest,
    QueryResponse,
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safeguard for Render 512MB tier
MAX_PENDING_PREVIEWS = 10
PREVIEW_TTL_SECONDS = 30 * 60
UPLOAD_READ_CHUNK_BYTES = 1024 * 1024
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.validate_api_key()

    generator = GroqGenerator(settings=settings)
    embedder = SentenceTransformerEmbedder(settings=settings)
    threading.Thread(
        target=_warm_embedding_model,
        args=(embedder,),
        name="sentence-transformer-warmup",
        daemon=True,
    ).start()
    parser = ScientificPDFParser(
        chunk_size=RAG_CHUNK_SIZE,
        chunk_overlap=RAG_CHUNK_OVERLAP,
        include_references=RAG_INCLUDE_REFERENCES,
    )
    retriever = HybridRetriever(settings=settings, embedder=embedder)
    rag_pipeline = ScientificRAGPipeline(retriever=retriever, generator=generator)

    app.state.settings = settings
    app.state.parser = parser
    app.state.retriever = retriever
    app.state.rag_pipeline = rag_pipeline
    try:
        yield
    finally:
        retriever.close()


def _parse_cors_origins(raw: str = "*") -> list[str]:
    raw = raw.strip()
    if raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


async def _read_upload_with_limit(file: UploadFile) -> bytes:
    """Read an upload incrementally and reject it before excessive buffering."""
    payload = bytearray()
    while True:
        chunk = await file.read(UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        payload.extend(chunk)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="PDF exceeds the 25 MB free-tier upload limit.",
            )
    return bytes(payload)


def _warm_embedding_model(embedder: SentenceTransformerEmbedder) -> None:
    """Load model weights asynchronously; keep startup available if preload fails."""
    try:
        embedder.warmup()
    except Exception:
        logger.exception("Local embedding model preload failed; it will load on first use.")


def create_app(
    *,
    settings: Settings | None = None,
    parser: ScientificPDFParser | None = None,
    retriever: HybridRetriever | None = None,
    rag_pipeline: ScientificRAGPipeline | None = None,
) -> FastAPI:
    """App factory supporting both production lifespan and isolated unit testing."""
    use_custom_deps = any(x is not None for x in (settings, parser, retriever, rag_pipeline))

    app = FastAPI(
        title="Scientific Paper RAG Assistant API",
        version="1.0.0",
        description=(
            "Scientific Literature RAG API powered by PyMuPDF4LLM, ChromaDB, hybrid search, "
            "Groq generation, and local Sentence Transformers embeddings."
        ),
        lifespan=None if use_custom_deps else lifespan,
    )
    if use_custom_deps and (retriever is None or rag_pipeline is None):
        raise ValueError(
            "Custom app dependencies must include both retriever and rag_pipeline."
        )
    app.state.pending_parses = {}
    app.state.pending_parses_lock = threading.Lock()

    if use_custom_deps:
        app.state.settings = settings or get_settings()
        app.state.parser = parser or ScientificPDFParser()
        app.state.retriever = retriever
        app.state.rag_pipeline = rag_pipeline

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(
            (settings or get_settings()).cors_allow_origins
        ),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check(request: Request) -> HealthResponse:
        ret: HybridRetriever = request.app.state.retriever
        cfg: Settings = request.app.state.settings
        papers = await run_in_threadpool(ret.list_papers)
        total_chunks = await run_in_threadpool(ret.collection.count)
        return HealthResponse(
            status="ok",
            indexed_papers=len(papers),
            total_chunks=total_chunks,
            generation_model=cfg.groq_generation_model,
            embedding_model=cfg.local_embedding_model,
        )

    @app.get("/papers", response_model=PaperListResponse, tags=["Papers"])
    async def list_indexed_papers(request: Request) -> PaperListResponse:
        ret: HybridRetriever = request.app.state.retriever
        papers_raw = await run_in_threadpool(ret.list_papers)
        papers = [PaperSummary(**p) for p in papers_raw]
        return PaperListResponse(papers=papers, total_papers=len(papers))

    @app.get("/papers/{paper_id}", response_model=PaperSummary, tags=["Papers"])
    async def get_paper(request: Request, paper_id: str) -> PaperSummary:
        ret: HybridRetriever = request.app.state.retriever
        papers_raw = await run_in_threadpool(ret.list_papers)
        match = next((p for p in papers_raw if p["paper_id"] == paper_id), None)
        if match is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Paper '{paper_id}' was not found in the index.",
            )
        return PaperSummary(**match)

    @app.post("/papers/preview", response_model=PaperPreviewResponse, tags=["Papers"])
    async def preview_paper(
        request: Request,
        file: UploadFile = File(...),
    ) -> PaperPreviewResponse:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files (.pdf) are supported.",
            )
        payload = await _read_upload_with_limit(file)
        if not payload:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF file is empty.",
            )
        safe_name = Path(file.filename).name
        parser: ScientificPDFParser = request.app.state.parser

        def _parse_pdf():
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_pdf = Path(tmp_dir) / safe_name
                tmp_pdf.write_bytes(payload)
                return parser.parse_pdf(tmp_pdf)

        try:
            parsed = await run_in_threadpool(_parse_pdf)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Could not read this PDF: {exc}",
            ) from exc
        if not parsed.chunks:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No extractable text or table passages were found in this PDF.",
            )

        preview_id = uuid.uuid4().hex
        pending = request.app.state.pending_parses
        lock = request.app.state.pending_parses_lock
        now = time.monotonic()
        with lock:
            expired = [
                key
                for key, item in pending.items()
                if now - item["created_at"] > PREVIEW_TTL_SECONDS
            ]
            for key in expired:
                pending.pop(key, None)
            if len(pending) >= MAX_PENDING_PREVIEWS:
                oldest_key = min(pending, key=lambda key: pending[key]["created_at"])
                pending.pop(oldest_key, None)
            pending[preview_id] = {
                "created_at": now,
                "source_filename": safe_name,
                "parsed": parsed,
            }

        return PaperPreviewResponse(
            preview_id=preview_id,
            paper_title=parsed.paper_title,
            source_filename=safe_name,
            total_pages=parsed.total_pages,
            sections_detected=parsed.sections_detected,
            table_count=parsed.table_count,
            chunk_count=len(parsed.chunks),
            quality_warnings=parsed.quality_warnings,
            processing_timings_ms=parsed.processing_timings_ms,
            sample_chunks=[
                PaperPreviewChunk(
                    section=chunk.section,
                    page_number=chunk.page_number,
                    chunk_type=chunk.chunk_type,
                    excerpt=chunk.content[:500],
                )
                for chunk in parsed.chunks[:3]
            ],
        )

    @app.post(
        "/papers/ingest/confirm",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Papers"],
    )
    async def confirm_paper_ingest(
        request: Request,
        confirmation: ConfirmPaperIngestRequest,
    ) -> IngestResponse:
        pending = request.app.state.pending_parses
        lock = request.app.state.pending_parses_lock
        with lock:
            preview = pending.get(confirmation.preview_id)
        if preview is None or time.monotonic() - preview["created_at"] > PREVIEW_TTL_SECONDS:
            with lock:
                pending.pop(confirmation.preview_id, None)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="This PDF preview expired. Upload the file again to review it.",
            )

        parsed = preview["parsed"]
        if parsed.quality_warnings and not confirmation.accept_quality_warnings:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Review the extraction warnings and confirm that you want to index this PDF.",
            )

        retriever: HybridRetriever = request.app.state.retriever
        t0 = time.perf_counter()
        try:
            chunks_indexed = await run_in_threadpool(retriever.index_chunks, parsed.chunks)
        except Exception as exc:
            if _is_groq_api_error(exc):
                raise _map_provider_http_error(exc) from exc
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to index PDF: {exc}",
            ) from exc

        with lock:
            pending.pop(confirmation.preview_id, None)
        return IngestResponse(
            paper_id=parsed.paper_id,
            paper_title=parsed.paper_title,
            source_filename=preview["source_filename"],
            total_pages=parsed.total_pages,
            sections_detected=parsed.sections_detected,
            table_count=parsed.table_count,
            chunks_indexed=chunks_indexed,
            ingestion_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            processing_timings_ms={
                **parsed.processing_timings_ms,
                "indexing": round((time.perf_counter() - t0) * 1000, 2),
            },
            quality_warnings=parsed.quality_warnings,
        )

    @app.delete("/papers/preview/{preview_id}", tags=["Papers"])
    async def discard_paper_preview(request: Request, preview_id: str) -> dict[str, bool]:
        pending = request.app.state.pending_parses
        lock = request.app.state.pending_parses_lock
        with lock:
            discarded = pending.pop(preview_id, None) is not None
        return {"discarded": discarded}

    @app.post(
        "/papers/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Papers"],
    )
    async def ingest_paper(
        request: Request,
        file: UploadFile = File(...),
    ) -> IngestResponse:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files (.pdf) are supported.",
            )

        payload = await _read_upload_with_limit(file)
        if not payload:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF file is empty.",
            )
        pdf_parser: ScientificPDFParser = request.app.state.parser
        ret: HybridRetriever = request.app.state.retriever

        def _process_pdf() -> IngestResponse:
            t0 = time.perf_counter()
            safe_name = Path(file.filename or "paper.pdf").name
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_pdf = Path(tmp_dir) / safe_name
                tmp_pdf.write_bytes(payload)
                parsed = pdf_parser.parse_pdf(tmp_pdf)

            if not parsed.chunks:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="No extractable text or table chunks found in this PDF.",
                )

            chunks_indexed = ret.index_chunks(parsed.chunks)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            return IngestResponse(
                paper_id=parsed.paper_id,
                paper_title=parsed.paper_title,
                source_filename=safe_name,
                total_pages=parsed.total_pages,
                sections_detected=parsed.sections_detected,
                table_count=parsed.table_count,
                chunks_indexed=chunks_indexed,
                ingestion_latency_ms=elapsed_ms,
                quality_warnings=parsed.quality_warnings,
            )

        try:
            return await run_in_threadpool(_process_pdf)
        except HTTPException:
            raise
        except Exception as exc:
            if _is_groq_api_error(exc):
                raise _map_provider_http_error(exc) from exc
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to ingest PDF: {exc}",
            ) from exc

    @app.delete(
        "/papers/{paper_id}",
        response_model=DeletePaperResponse,
        tags=["Papers"],
    )
    async def delete_paper(request: Request, paper_id: str) -> DeletePaperResponse:
        ret: HybridRetriever = request.app.state.retriever
        deleted = await run_in_threadpool(ret.delete_paper, paper_id)
        if deleted == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Paper '{paper_id}' was not found in the index.",
            )
        return DeletePaperResponse(
            paper_id=paper_id,
            chunks_deleted=deleted,
            status="deleted",
        )

    @app.post("/query", response_model=QueryResponse, tags=["RAG"])
    async def query_papers(
        request: Request,
        body: QueryRequest,
    ) -> QueryResponse:
        pipeline: ScientificRAGPipeline = request.app.state.rag_pipeline
        try:
            result: dict[str, Any] = await run_in_threadpool(
                pipeline.answer_question,
                body.query,
                paper_ids=body.paper_ids,
                top_k=body.top_k,
                use_reranker=body.use_reranker,
            )
            return QueryResponse(**result)
        except Exception as exc:
            if _is_groq_api_error(exc):
                raise _map_provider_http_error(exc) from exc
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"RAG query failed: {exc}",
            ) from exc

    @app.get("/evaluation/latest", tags=["Evaluation"])
    async def get_latest_evaluation() -> dict[str, Any]:
        report_path = Path(__file__).resolve().parents[1] / "evaluation" / "reports" / "latest_benchmark.json"
        if not report_path.exists():
            return {"available": False, "runs": []}
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            data["available"] = True
            return data
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to read benchmark report: {exc}",
            ) from exc

    return app


def _is_groq_api_error(exc: Exception) -> bool:
    module = type(exc).__module__
    return (module == "groq" or module.startswith("groq.")) and hasattr(exc, "status_code")


def _map_provider_http_error(exc: Exception) -> HTTPException:
    code = getattr(exc, "status_code", 502)
    if code == 429:
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Groq rate limit reached. Please wait a moment and retry.",
        )
    if code in {400, 401, 403}:
        return HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream Groq authentication/request error ({code}): {exc.message}",
        )
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=f"Upstream Groq API error ({code}): {exc.message}",
    )


app = create_app()
