"""Hybrid retrieval engine: ChromaDB dense vectors + scientific BM25 + RRF + FlashRank."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any, Callable, Protocol

import chromadb
from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi

from backend.config import Settings, get_settings
from backend.core.local_embedder import SentenceTransformerEmbedder
from backend.core.pdf_parser import DocumentChunk
from backend.core.stage_instrumentation import StageRecorder, timed_stage


class EmbedderProtocol(Protocol):
    """Minimal embedding interface for dependency injection and deterministic testing."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class RerankerProtocol(Protocol):
    """Minimal reranking interface returning [{"id": str, "score": float}, ...]."""

    def rerank(self, query: str, passages: list[dict[str, Any]]) -> list[dict[str, Any]]: ...


_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*")


def tokenize_scientific(text: str) -> list[str]:
    """Tokenize scientific prose while preserving symbols, decimals, and compound IDs.

    Examples:
    - "BNT162b2" -> ["bnt162b2"]
    - "SARS-CoV-2" -> ["sars-cov-2", "sars", "cov", "2"]
    - "0.001" -> ["0.001"]
    """
    raw_tokens = _TOKEN_SPLIT_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok or "/" in tok or "_" in tok:
            sub_parts = re.split(r"[-/_]+", tok)
            tokens.extend(part for part in sub_parts if part and part != tok)
    return tokens


@dataclass(slots=True)
class RetrievedChunk:
    """Ranked scientific chunk with full retrieval diagnostics and provenance."""

    chunk_id: str
    content: str
    paper_id: str
    paper_title: str
    source_filename: str
    section: str
    page_number: int
    page_end: int
    chunk_type: str
    dense_rank: int | None
    dense_score: float | None
    bm25_rank: int | None
    bm25_score: float | None
    rrf_score: float
    rerank_score: float | None
    final_score: float

    def citation_tag(self) -> str:
        page_label = (
            f"Page {self.page_number}"
            if self.page_number == self.page_end
            else f"Pages {self.page_number}-{self.page_end}"
        )
        return f"[{self.paper_title}, {self.section}, {page_label}]"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["citation_tag"] = self.citation_tag()
        return data


class _FlashRankAdapter:
    """Lazy-loaded ONNX FlashRank cross-encoder (~40MB, Render 512MB friendly)."""

    def __init__(
        self,
        model_name: str,
        cache_dir: Path,
        *,
        ranker_factory: Callable[..., Any] | None = None,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.max_length = max_length
        self._ranker_factory = ranker_factory or Ranker
        self._ranker: Any | None = None

    def _get_ranker(self, stage_recorder: StageRecorder | None = None) -> Any:
        if self._ranker is None:
            details = {
                "model_name": self.model_name,
                "disk_cache_hit": (self.cache_dir / self.model_name).is_dir(),
                "max_length": self.max_length,
            }
            with timed_stage(
                stage_recorder,
                "reranker_initialization",
                details=details,
            ) as stage_details:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                self._ranker = self._ranker_factory(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                    max_length=self.max_length,
                )
                session = getattr(self._ranker, "session", None)
                if session is not None and hasattr(session, "get_providers"):
                    stage_details["execution_providers"] = list(session.get_providers())
        elif stage_recorder is not None:
            stage_recorder.record_stage(
                "reranker_initialization",
                status="ok",
                duration_ms=0.0,
                details={
                    "model_name": self.model_name,
                    "memory_cache_hit": True,
                    "execution_providers": self._execution_providers(self._ranker),
                },
            )
        return self._ranker

    @staticmethod
    def _execution_providers(ranker: Any) -> list[str]:
        session = getattr(ranker, "session", None)
        if session is None or not hasattr(session, "get_providers"):
            return []
        return list(session.get_providers())

    def rerank(
        self,
        query: str,
        passages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return self.rerank_timed(query, passages, stage_recorder=None)

    def rerank_timed(
        self,
        query: str,
        passages: list[dict[str, Any]],
        *,
        stage_recorder: StageRecorder | None,
    ) -> list[dict[str, Any]]:
        if not passages:
            return []
        ranker = self._get_ranker(stage_recorder)
        request = RerankRequest(query=query, passages=passages)
        details = {
            "model_name": self.model_name,
            "candidate_count": len(passages),
            "execution_providers": self._execution_providers(ranker),
        }
        if stage_recorder is None:
            return ranker.rerank(request)

        original_tokenizer = getattr(ranker, "tokenizer", None)
        original_session = getattr(ranker, "session", None)
        try:
            if original_tokenizer is not None:
                ranker.tokenizer = _TimedTokenizer(original_tokenizer, stage_recorder)
            if original_session is not None:
                ranker.session = _TimedONNXSession(original_session, stage_recorder)
            with timed_stage(
                stage_recorder,
                "flashrank_rerank_total",
                details=details,
            ):
                return ranker.rerank(request)
        finally:
            if original_tokenizer is not None:
                ranker.tokenizer = original_tokenizer
            if original_session is not None:
                ranker.session = original_session


class _TimedTokenizer:
    def __init__(self, tokenizer: Any, stage_recorder: StageRecorder) -> None:
        self._tokenizer = tokenizer
        self._stage_recorder = stage_recorder

    def encode_batch(self, pairs: list[list[str]]) -> Any:
        with timed_stage(
            self._stage_recorder,
            "flashrank_tokenization",
            details={"pair_count": len(pairs)},
        ):
            return self._tokenizer.encode_batch(pairs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


class _TimedONNXSession:
    def __init__(self, session: Any, stage_recorder: StageRecorder) -> None:
        self._session = session
        self._stage_recorder = stage_recorder

    def run(self, output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        input_ids = input_feed.get("input_ids")
        pair_count = int(input_ids.shape[0]) if input_ids is not None else None
        with timed_stage(
            self._stage_recorder,
            "flashrank_onnx_inference",
            details={
                "pair_count": pair_count,
                "execution_providers": list(self._session.get_providers()),
            },
        ):
            return self._session.run(output_names, input_feed, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


class HybridRetriever:
    """Combines ChromaDB dense search, BM25 sparse search, RRF, and FlashRank reranking."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        persist_dir: Path | str | None = None,
        collection_name: str | None = None,
        embedder: EmbedderProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        reranker_model: str = "ms-marco-MiniLM-L-12-v2",
        reranker_max_length: int = 512,
    ) -> None:
        self.settings = settings or get_settings()
        self.persist_dir = Path(persist_dir or self.settings.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or self.settings.chroma_collection_name

        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

        self._embedder = embedder
        self._reranker = reranker or _FlashRankAdapter(
            model_name=reranker_model,
            cache_dir=self.persist_dir.parent / "flashrank_cache",
            max_length=reranker_max_length,
        )

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # In-memory BM25 index synchronized from ChromaDB on disk
        self._bm25_ids: list[str] = []
        self._bm25_docs: list[str] = []
        self._bm25_metas: list[dict[str, Any]] = []
        self._bm25_index: BM25Okapi | None = None
        self.rebuild_bm25_index()

    def close(self) -> None:
        """Stop Chroma's local system and release persistent database files."""
        system = getattr(self._client, "_system", None)
        if system is not None:
            system.stop()

    @property
    def embedder(self) -> EmbedderProtocol:
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder(settings=self.settings)
        return self._embedder

    def rebuild_bm25_index(self) -> int:
        """Synchronize the in-memory BM25 corpus directly from persistent ChromaDB."""
        total = self.collection.count()
        if total == 0:
            self._bm25_ids = []
            self._bm25_docs = []
            self._bm25_metas = []
            self._bm25_index = None
            return 0

        snapshot = self.collection.get(include=["documents", "metadatas"])
        ids = snapshot.get("ids") or []
        docs = snapshot.get("documents") or []
        metas = snapshot.get("metadatas") or []

        self._bm25_ids = list(ids)
        self._bm25_docs = [d or "" for d in docs]
        self._bm25_metas = [dict(m or {}) for m in metas]

        tokenized = [tokenize_scientific(doc) for doc in self._bm25_docs]
        self._bm25_index = BM25Okapi(tokenized) if tokenized else None
        return len(self._bm25_ids)

    def _update_bm25_incrementally(self, new_chunks: list[DocumentChunk]) -> None:
        """Update the in-memory BM25 documents without rereading ChromaDB."""
        existing_ids = set(self._bm25_ids)
        for chunk in new_chunks:
            if chunk.chunk_id not in existing_ids:
                self._bm25_ids.append(chunk.chunk_id)
                self._bm25_docs.append(chunk.content)
                self._bm25_metas.append(dict(chunk.metadata))
                existing_ids.add(chunk.chunk_id)
            else:
                idx = self._bm25_ids.index(chunk.chunk_id)
                self._bm25_docs[idx] = chunk.content
                self._bm25_metas[idx] = dict(chunk.metadata)
        tokenized = [tokenize_scientific(doc) for doc in self._bm25_docs]
        self._bm25_index = BM25Okapi(tokenized) if tokenized else None

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Index chunks, reusing vectors for unchanged records to avoid API calls."""
        if not chunks:
            return 0

        ids = [chunk.chunk_id for chunk in chunks]
        snapshot = self.collection.get(
            ids=ids,
            include=["documents", "metadatas", "embeddings"],
        )
        snapshot_embeddings = snapshot.get("embeddings")
        if snapshot_embeddings is None:
            snapshot_embeddings = []
        existing = {
            chunk_id: {
                "document": document or "",
                "metadata": dict(metadata or {}),
                "embedding": list(embedding) if embedding is not None else None,
            }
            for chunk_id, document, metadata, embedding in zip(
                snapshot.get("ids") or [],
                snapshot.get("documents") or [],
                snapshot.get("metadatas") or [],
                snapshot_embeddings,
            )
        }

        vectors: dict[str, list[float]] = {}
        chunks_to_embed: list[DocumentChunk] = []
        chunks_to_upsert: list[DocumentChunk] = []
        for chunk in chunks:
            previous = existing.get(chunk.chunk_id)
            if previous and previous["document"] == chunk.content and previous["embedding"] is not None:
                vectors[chunk.chunk_id] = previous["embedding"]
                if previous["metadata"] != chunk.metadata:
                    chunks_to_upsert.append(chunk)
            else:
                chunks_to_embed.append(chunk)
                chunks_to_upsert.append(chunk)

        if not chunks_to_upsert:
            return len(chunks)

        if chunks_to_embed:
            new_vectors = self.embedder.embed_documents([chunk.content for chunk in chunks_to_embed])
            if len(new_vectors) != len(chunks_to_embed):
                raise RuntimeError(
                    f"Expected {len(chunks_to_embed)} embeddings, got {len(new_vectors)}."
                )
            vectors.update(
                (chunk.chunk_id, vector)
                for chunk, vector in zip(chunks_to_embed, new_vectors)
            )

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks_to_upsert],
            embeddings=[vectors[chunk.chunk_id] for chunk in chunks_to_upsert],
            documents=[chunk.content for chunk in chunks_to_upsert],
            metadatas=[dict(chunk.metadata) for chunk in chunks_to_upsert],
        )
        self._update_bm25_incrementally(chunks)
        return len(chunks)

    def delete_paper(self, paper_id: str) -> int:
        """Remove all chunks belonging to a paper_id and refresh BM25."""
        existing = self.collection.get(where={"paper_id": paper_id}, include=[])
        target_ids = existing.get("ids") or []
        if not target_ids:
            return 0
        self.collection.delete(ids=target_ids)
        self.rebuild_bm25_index()
        return len(target_ids)

    def list_papers(self) -> list[dict[str, Any]]:
        """Summarize all indexed papers stored in ChromaDB."""
        if self.collection.count() == 0:
            return []

        snapshot = self.collection.get(include=["metadatas"])
        metas = snapshot.get("metadatas") or []
        papers: dict[str, dict[str, Any]] = {}
        for meta in metas:
            if not meta:
                continue
            pid = str(meta.get("paper_id", "unknown"))
            entry = papers.setdefault(
                pid,
                {
                    "paper_id": pid,
                    "paper_title": str(meta.get("paper_title", "Untitled")),
                    "source_filename": str(meta.get("source_filename", "")),
                    "chunk_count": 0,
                    "table_count": 0,
                    "sections": set(),
                    "max_page": 0,
                },
            )
            entry["chunk_count"] += 1
            if meta.get("chunk_type") == "table":
                entry["table_count"] += 1
            if meta.get("section"):
                entry["sections"].add(str(meta["section"]))
            entry["max_page"] = max(entry["max_page"], int(meta.get("page_end", 0)))

        result = []
        for entry in papers.values():
            entry["sections"] = sorted(entry["sections"])
            result.append(entry)
        return sorted(result, key=lambda x: x["paper_title"].lower())

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        rerank_top_n: int = 15,
        paper_ids: list[str] | None = None,
        use_reranker: bool = True,
        retrieval_mode: str = "hybrid",
        stage_recorder: StageRecorder | None = None,
    ) -> list[RetrievedChunk]:
        """Run Hybrid Search (ChromaDB + BM25 -> RRF -> optional Cross-Encoder Rerank)."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        if retrieval_mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(
                f"Unsupported retrieval_mode {retrieval_mode!r}; "
                "expected 'dense', 'bm25', or 'hybrid'."
            )

        total_docs = self.collection.count()
        if total_docs == 0:
            return []

        allowed_papers = set(paper_ids) if paper_ids else None

        # 1. Dense Semantic Search (ChromaDB)
        dense_details: dict[str, Any] = {"limit": dense_top_k}
        if retrieval_mode in {"dense", "hybrid"}:
            with timed_stage(
                stage_recorder,
                "dense_retrieval",
                details=dense_details,
            ) as stage_details:
                dense_hits = self._dense_search(
                    cleaned_query,
                    top_k=dense_top_k,
                    paper_ids=paper_ids,
                )
                stage_details["candidate_count"] = len(dense_hits)
        else:
            dense_hits = []
            if stage_recorder is not None:
                stage_recorder.record_stage(
                    "dense_retrieval",
                    status="skipped",
                    duration_ms=0.0,
                    details={**dense_details, "reason": "retrieval mode excludes dense"},
                )

        # 2. Sparse Lexical Search (BM25)
        bm25_details: dict[str, Any] = {"limit": bm25_top_k}
        if retrieval_mode in {"bm25", "hybrid"}:
            with timed_stage(
                stage_recorder,
                "bm25_retrieval",
                details=bm25_details,
            ) as stage_details:
                bm25_hits = self._bm25_search(
                    cleaned_query,
                    top_k=bm25_top_k,
                    allowed_papers=allowed_papers,
                )
                stage_details["candidate_count"] = len(bm25_hits)
        else:
            bm25_hits = []
            if stage_recorder is not None:
                stage_recorder.record_stage(
                    "bm25_retrieval",
                    status="skipped",
                    duration_ms=0.0,
                    details={**bm25_details, "reason": "retrieval mode excludes BM25"},
                )

        # 3. Reciprocal Rank Fusion (RRF)
        fusion_details: dict[str, Any] = {
            "dense_candidate_count": len(dense_hits),
            "bm25_candidate_count": len(bm25_hits),
            "rrf_k": self.rrf_k,
        }
        with timed_stage(
            stage_recorder,
            "rrf_fusion",
            details=fusion_details,
        ) as stage_details:
            fused = self._reciprocal_rank_fusion(dense_hits, bm25_hits)
            stage_details["fused_candidate_count"] = len(fused)
        if not fused:
            return []

        candidates = fused[: max(top_k, rerank_top_n)]
        rerank_details = {
            "candidate_limit": max(top_k, rerank_top_n),
            "candidate_count": len(candidates),
            "enabled": use_reranker,
        }
        if stage_recorder is not None:
            stage_recorder.record_stage(
                "retrieval_candidates",
                status="ok",
                duration_ms=0.0,
                details={
                    "candidate_count": len(candidates),
                    "retrieved_chunk_ids": [chunk.chunk_id for chunk in candidates],
                    "sources": [
                        {
                            "chunk_id": chunk.chunk_id,
                            "section": chunk.section,
                            "citation_tag": chunk.citation_tag(),
                        }
                        for chunk in candidates
                    ],
                },
            )

        # 4. Lightweight Neural Cross-Encoder Reranking (FlashRank)
        if use_reranker and candidates:
            passages = [
                {
                    "id": cand.chunk_id,
                    "text": cand.content,
                }
                for cand in candidates
            ]
            timed_rerank = getattr(self._reranker, "rerank_timed", None)
            with timed_stage(
                stage_recorder,
                "reranking",
                details=rerank_details,
            ) as stage_details:
                reranked = (
                    timed_rerank(
                        cleaned_query,
                        passages,
                        stage_recorder=stage_recorder,
                    )
                    if callable(timed_rerank)
                    else self._reranker.rerank(cleaned_query, passages)
                )
                stage_details["reranked_candidate_count"] = len(reranked)
            score_by_id = {
                str(item["id"]): float(item["score"]) for item in reranked
            }
            for cand in candidates:
                if cand.chunk_id in score_by_id:
                    cand.rerank_score = score_by_id[cand.chunk_id]
                    cand.final_score = cand.rerank_score

            candidates.sort(key=lambda c: c.final_score, reverse=True)
        elif stage_recorder is not None:
            stage_recorder.record_stage(
                "reranking",
                status="skipped",
                duration_ms=0.0,
                details=rerank_details,
            )

        return candidates[:top_k]

    def _dense_search(
        self,
        query: str,
        *,
        top_k: int,
        paper_ids: list[str] | None,
    ) -> list[dict[str, Any]]:
        where_filter: dict[str, Any] | None = None
        if paper_ids:
            if len(paper_ids) == 1:
                where_filter = {"paper_id": paper_ids[0]}
            else:
                where_filter = {"paper_id": {"$in": paper_ids}}

        n_results = top_k
        query_vec = self.embedder.embed_query(query)
        res = self.collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            cosine_sim = max(0.0, 1.0 - float(dist))
            hits.append(
                {
                    "chunk_id": cid,
                    "content": doc or "",
                    "metadata": dict(meta or {}),
                    "rank": rank,
                    "score": round(cosine_sim, 6),
                }
            )
        return hits

    def _bm25_search(
        self,
        query: str,
        *,
        top_k: int,
        allowed_papers: set[str] | None,
    ) -> list[dict[str, Any]]:
        if self._bm25_index is None or not self._bm25_ids:
            return []

        query_tokens = tokenize_scientific(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25_index.get_scores(query_tokens)
        scored_indices: list[tuple[int, float]] = []
        for idx, score in enumerate(raw_scores):
            if score <= 0.0:
                continue
            meta = self._bm25_metas[idx]
            if allowed_papers and str(meta.get("paper_id")) not in allowed_papers:
                continue
            scored_indices.append((idx, float(score)))

        scored_indices.sort(key=lambda pair: pair[1], reverse=True)
        hits: list[dict[str, Any]] = []
        for rank, (idx, score) in enumerate(scored_indices[:top_k], start=1):
            hits.append(
                {
                    "chunk_id": self._bm25_ids[idx],
                    "content": self._bm25_docs[idx],
                    "metadata": self._bm25_metas[idx],
                    "rank": rank,
                    "score": round(score, 6),
                }
            )
        return hits

    def _reciprocal_rank_fusion(
        self,
        dense_hits: list[dict[str, Any]],
        bm25_hits: list[dict[str, Any]],
    ) -> list[RetrievedChunk]:
        pool: dict[str, dict[str, Any]] = {}

        for hit in dense_hits:
            cid = hit["chunk_id"]
            entry = pool.setdefault(
                cid,
                {
                    "content": hit["content"],
                    "metadata": hit["metadata"],
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                },
            )
            entry["dense_rank"] = hit["rank"]
            entry["dense_score"] = hit["score"]
            entry["rrf_score"] += self.dense_weight / (self.rrf_k + hit["rank"])

        for hit in bm25_hits:
            cid = hit["chunk_id"]
            entry = pool.setdefault(
                cid,
                {
                    "content": hit["content"],
                    "metadata": hit["metadata"],
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "rrf_score": 0.0,
                },
            )
            entry["bm25_rank"] = hit["rank"]
            entry["bm25_score"] = hit["score"]
            entry["rrf_score"] += self.bm25_weight / (self.rrf_k + hit["rank"])

        fused_chunks: list[RetrievedChunk] = []
        for cid, info in pool.items():
            meta = info["metadata"]
            rrf_val = round(info["rrf_score"], 6)
            fused_chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    content=info["content"],
                    paper_id=str(meta.get("paper_id", "")),
                    paper_title=str(meta.get("paper_title", "Untitled")),
                    source_filename=str(meta.get("source_filename", "")),
                    section=str(meta.get("section", "Unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    page_end=int(meta.get("page_end", 1)),
                    chunk_type=str(meta.get("chunk_type", "text")),
                    dense_rank=info["dense_rank"],
                    dense_score=info["dense_score"],
                    bm25_rank=info["bm25_rank"],
                    bm25_score=info["bm25_score"],
                    rrf_score=rrf_val,
                    rerank_score=None,
                    final_score=rrf_val,
                )
            )

        fused_chunks.sort(key=lambda c: c.rrf_score, reverse=True)
        return fused_chunks
