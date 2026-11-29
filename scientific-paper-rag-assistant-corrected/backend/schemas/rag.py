"""Pydantic request and response schemas for the Scientific Paper RAG API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    indexed_papers: int
    total_chunks: int
    generation_model: str
    embedding_model: str


class PaperSummary(BaseModel):
    paper_id: str
    paper_title: str
    source_filename: str
    chunk_count: int
    table_count: int
    sections: list[str]
    max_page: int


class PaperListResponse(BaseModel):
    papers: list[PaperSummary]
    total_papers: int


class IngestResponse(BaseModel):
    paper_id: str
    paper_title: str
    source_filename: str
    total_pages: int
    sections_detected: list[str]
    table_count: int
    chunks_indexed: int
    ingestion_latency_ms: float
    processing_timings_ms: dict[str, float] = Field(default_factory=dict)
    quality_warnings: list[str] = Field(default_factory=list)


class PaperPreviewChunk(BaseModel):
    section: str
    page_number: int
    chunk_type: str
    excerpt: str


class PaperPreviewResponse(BaseModel):
    preview_id: str
    paper_title: str
    source_filename: str
    total_pages: int
    sections_detected: list[str]
    table_count: int
    chunk_count: int
    quality_warnings: list[str]
    processing_timings_ms: dict[str, float] = Field(default_factory=dict)
    sample_chunks: list[PaperPreviewChunk]


class ConfirmPaperIngestRequest(BaseModel):
    preview_id: str = Field(..., min_length=16, max_length=64)
    accept_quality_warnings: bool = False


class DeletePaperResponse(BaseModel):
    paper_id: str
    chunks_deleted: int
    status: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    paper_ids: list[str] | None = Field(default=None)
    top_k: int = Field(default=5, ge=1, le=15)
    use_reranker: bool = Field(default=True)


class SourceEvidence(BaseModel):
    chunk_id: str
    paper_id: str
    paper_title: str
    source_filename: str
    section: str
    page_number: int
    page_end: int
    chunk_type: str
    citation_tag: str
    content: str
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float
    rerank_score: float | None = None
    final_score: float


class QueryResponse(BaseModel):
    query: str
    answer: str
    insufficient_evidence: bool
    missing_information: str | None = None
    cited_sources: list[str]
    sources: list[SourceEvidence]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    model_used: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
