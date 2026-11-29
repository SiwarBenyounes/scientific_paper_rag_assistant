"""Grounded scientific RAG orchestration with strict inline citations."""

from __future__ import annotations

import json
import hashlib
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from backend.core.retriever import HybridRetriever, RetrievedChunk
from backend.core.citation_validation import validate_citations
from backend.core.stage_instrumentation import StageRecorder, timed_stage


class TextGeneratorProtocol(Protocol):
    """Minimal generation interface for dependency injection and testing."""

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        response_mime_type: str | None = None,
        response_schema: Any | None = None,
    ) -> dict[str, Any]: ...


class _GroundedAnswerSchema(BaseModel):
    """Structured JSON schema enforced on the RAG synthesis response."""

    answer: str = Field(
        description=(
            "Scientifically precise answer grounded exclusively in the provided excerpts, "
            "with inline citations formatted exactly like [Paper Title, Section, Page X]."
        )
    )
    insufficient_evidence: bool = Field(
        description=(
            "True if the provided excerpts do not contain enough evidence to answer "
            "part or all of the user's question."
        )
    )
    missing_information: str | None = Field(
        default=None,
        description=(
            "If insufficient_evidence is true, concisely state what specific evidence "
            "is missing from the uploaded papers; otherwise null."
        ),
    )
    cited_sources: list[str] = Field(
        default_factory=list,
        description="List of exact citation tags referenced in the answer.",
    )


_SYSTEM_INSTRUCTION = """You are a rigorous Scientific Literature Research Assistant.

STRICT GROUNDING RULES:
1. Answer ONLY using facts, equations, statistical figures, and methodologies explicitly present in the provided <EXCERPT> blocks.
2. NEVER rely on outside knowledge or extrapolate beyond the provided papers.
3. Every factual, numerical, or methodological claim MUST include an inline citation copying the exact citation tag from the excerpt header, e.g. [Paper Title, Section, Page X].
4. Preserve statistical metrics verbatim (e.g., p-values, hazard ratios, confidence intervals, ± standard deviations, sample sizes).
5. Do not define symbols, abbreviations, or methods beyond what the excerpts explicitly state, even when a conventional definition seems obvious.
6. If the retrieved excerpts do not contain sufficient evidence to answer the question (or a sub-part of it), set `insufficient_evidence` to true, explicitly state what is missing in both `answer` and `missing_information`, and DO NOT fabricate an answer."""


class ScientificRAGPipeline:
    """Executes hybrid retrieval, grounded synthesis, and structured provenance."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        generator: TextGeneratorProtocol,
    ) -> None:
        self.retriever = retriever
        self.generator = generator

    def answer_question(
        self,
        query: str,
        *,
        paper_ids: list[str] | None = None,
        top_k: int = 5,
        use_reranker: bool = True,
        retrieval_mode: str = "hybrid",
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        rerank_top_n: int = 15,
        stage_recorder: StageRecorder | None = None,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()

        # 1. Hybrid Retrieval + Reranking
        t_ret = time.perf_counter()
        retrieval_details: dict[str, Any] = {
            "retrieval_mode": retrieval_mode,
            "top_k": top_k,
            "reranker_enabled": use_reranker,
            "dense_top_k": dense_top_k,
            "bm25_top_k": bm25_top_k,
            "rerank_top_n": rerank_top_n,
        }
        with timed_stage(
            stage_recorder,
            "retrieval",
            details=retrieval_details,
        ) as retrieval_stage_details:
            chunks = self.retriever.retrieve(
                query,
                top_k=top_k,
                paper_ids=paper_ids,
                use_reranker=use_reranker,
                retrieval_mode=retrieval_mode,
                dense_top_k=dense_top_k,
                bm25_top_k=bm25_top_k,
                rerank_top_n=rerank_top_n,
                stage_recorder=stage_recorder,
            )
            retrieval_stage_details["retrieval_latency_ms"] = round(
                (time.perf_counter() - t_ret) * 1000,
                2,
            )
            retrieval_stage_details["retrieved_chunk_ids"] = [
                chunk.chunk_id for chunk in chunks
            ]
        retrieval_latency_ms = float(retrieval_stage_details["retrieval_latency_ms"])
        if stage_recorder is not None:
            stage_recorder.record_stage(
                "retrieval_result",
                status="ok",
                duration_ms=0.0,
                details={
                    "top_k": top_k,
                    "retrieved_chunk_ids": [chunk.chunk_id for chunk in chunks],
                    "sources": [
                        {
                            "chunk_id": chunk.chunk_id,
                            "section": chunk.section,
                            "citation_tag": chunk.citation_tag(),
                        }
                        for chunk in chunks
                    ],
                    "returned_chunk_count": len(chunks),
                },
            )

        if not chunks:
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            return {
                "query": query,
                "answer": (
                    "No matching evidence was found in the currently indexed scientific papers. "
                    "Please upload relevant PDFs or broaden your paper filter."
                ),
                "insufficient_evidence": True,
                "missing_information": "No indexed excerpts matched the query.",
                "cited_sources": [],
                "sources": [],
                "retrieval_latency_ms": retrieval_latency_ms,
                "generation_latency_ms": 0.0,
                "total_latency_ms": total_ms,
                "model_used": "none",
                "prompt_tokens": 0,
                "output_tokens": 0,
            }

        # 2. Construct Grounded Context Prompt
        prompt = self._build_prompt(query, chunks)

        # 3. Grounded Synthesis via Groq
        t_gen = time.perf_counter()
        generation_details: dict[str, Any] = {
            "response_schema": _GroundedAnswerSchema.__name__,
        }
        if stage_recorder is not None:
            generator_settings = getattr(self.generator, "settings", None)
            generation_details.update({
                "model": getattr(
                    generator_settings,
                    "groq_generation_model",
                    None,
                ),
                "temperature": getattr(self.generator, "temperature", None),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "system_instruction_sha256": hashlib.sha256(
                    _SYSTEM_INSTRUCTION.encode("utf-8")
                ).hexdigest(),
                "schema_sha256": hashlib.sha256(
                    json.dumps(
                        _GroundedAnswerSchema.model_json_schema(),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            })
        with timed_stage(
            stage_recorder,
            "groq_generation",
            details=generation_details,
        ):
            gen_result = self.generator.generate_text(
                prompt,
                system_instruction=_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=_GroundedAnswerSchema,
            )
        generation_latency_ms = round((time.perf_counter() - t_gen) * 1000, 2)
        total_latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

        parsed_payload = self._parse_structured_output(
            gen_result["text"],
            chunks,
            stage_recorder=stage_recorder,
        )

        return {
            "query": query,
            "answer": parsed_payload["answer"],
            "insufficient_evidence": parsed_payload["insufficient_evidence"],
            "missing_information": parsed_payload["missing_information"],
            "cited_sources": parsed_payload["cited_sources"],
            "sources": [c.to_dict() for c in chunks],
            "retrieval_latency_ms": retrieval_latency_ms,
            "generation_latency_ms": generation_latency_ms,
            "total_latency_ms": total_latency_ms,
            "model_used": str(gen_result.get("model") or "unknown"),
            "prompt_tokens": gen_result.get("prompt_tokens"),
            "output_tokens": gen_result.get("output_tokens"),
        }

    def _build_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        excerpt_blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            excerpt_blocks.append(
                f'<EXCERPT index="{idx}" citation="{chunk.citation_tag()}" type="{chunk.chunk_type}">\n'
                f"{chunk.content}\n"
                f"</EXCERPT>"
            )

        joined_excerpts = "\n\n".join(excerpt_blocks)
        return (
            f"RESEARCH QUESTION:\n{query}\n\n"
            f"RETRIEVED SCIENTIFIC EXCERPTS:\n{joined_excerpts}\n\n"
            "Respond strictly in JSON matching the schema, citing exact tags like "
            "[Paper Title, Section, Page X] inline for every claim."
        )

    def _parse_structured_output(
        self,
        raw_text: str,
        chunks: list[RetrievedChunk],
        *,
        stage_recorder: StageRecorder | None = None,
    ) -> dict[str, Any]:
        valid_tags = [c.citation_tag() for c in chunks]
        try:
            with timed_stage(
                stage_recorder,
                "json_validation",
                details={"schema": _GroundedAnswerSchema.__name__},
            ):
                data = json.loads(raw_text)
                validated = _GroundedAnswerSchema.model_validate(data)

            return validate_citations(
                validated.answer,
                validated.cited_sources,
                valid_tags,
                insufficient_evidence=validated.insufficient_evidence,
                missing_information=validated.missing_information,
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            # Fail closed: never return unvalidated raw model output as an answer.
            return {
                "answer": "I cannot provide a validated answer because the generated response contains invalid structured JSON.",
                "insufficient_evidence": True,
                "missing_information": "The model response was not valid structured JSON.",
                "cited_sources": [],
            }
