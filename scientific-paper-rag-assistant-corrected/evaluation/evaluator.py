"""Automated RAG Evaluation Engine (Faithfulness, Answer Relevance, Context Precision@K)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel, Field

from backend.core.rag_pipeline import ScientificRAGPipeline, TextGeneratorProtocol


class _FaithfulnessJudgeSchema(BaseModel):
    claims: list[str] = Field(
        default_factory=list,
        description="Atomic factual claims extracted from the generated answer.",
    )
    supported_flags: list[bool] = Field(
        default_factory=list,
        description="Boolean list matching claims: true if strictly supported by context.",
    )
    rationale: str = Field(default="", description="Brief justification.")


class _RelevanceJudgeSchema(BaseModel):
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Relevance and completeness score from 0.0 (irrelevant) to 1.0 (fully answers question).",
    )
    rationale: str = Field(default="", description="Brief justification.")


class _ContextPrecisionJudgeSchema(BaseModel):
    chunk_relevances: list[bool] = Field(
        default_factory=list,
        description="Ordered boolean list (length = number of chunks): true if chunk helps answer the question.",
    )
    rationale: str = Field(default="", description="Brief justification.")


@dataclass(slots=True)
class EvalCaseResult:
    case_id: str
    category: str
    question: str
    answer: str
    expected_insufficient_evidence: bool
    predicted_insufficient_evidence: bool
    faithfulness: float
    answer_relevance: float
    context_precision: float
    citation_valid: bool
    abstention_correct: bool | None
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    top_retrieved_citations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_average_precision(relevances: list[bool]) -> float:
    """Compute Context Precision@K (Average Precision over ranked chunks)."""
    if not relevances:
        return 0.0
    relevant_count = 0
    precision_sum = 0.0
    for idx, is_rel in enumerate(relevances, start=1):
        if is_rel:
            relevant_count += 1
            precision_sum += relevant_count / idx
    if relevant_count == 0:
        return 0.0
    return round(precision_sum / relevant_count, 4)


def compute_faithfulness_score(supported_flags: list[bool]) -> float:
    """Compute ratio of context-supported atomic claims to total claims."""
    if not supported_flags:
        return 0.0
    supported = sum(1 for flag in supported_flags if flag)
    return round(supported / len(supported_flags), 4)


_CITATION_PATTERN = re.compile(r"\[[^\[\]]+,\s*[^\[\]]+,\s*Pages?\s*\d+(?:-\d+)?\]")


class RAGEvaluator:
    """Evaluates a ScientificRAGPipeline using an LLM judge and deterministic checks."""

    def __init__(
        self,
        *,
        rag_pipeline: ScientificRAGPipeline,
        judge_generator: TextGeneratorProtocol,
        judge_model: str | None = None,
    ) -> None:
        self.rag_pipeline = rag_pipeline
        self.judge = judge_generator
        self.judge_model = judge_model

    def evaluate_dataset(
        self,
        dataset: list[dict[str, Any]],
        *,
        top_k: int = 4,
        use_reranker: bool = True,
        label: str = "Hybrid RRF + FlashRank",
    ) -> dict[str, Any]:
        results: list[EvalCaseResult] = []

        for item in dataset:
            case_id = str(item["id"])
            category = str(item.get("category", "general"))
            question = str(item["question"])
            ground_truth = str(item["ground_truth"])
            expected_insufficient = bool(item.get("expected_insufficient_evidence", False))
            selected_title = item.get("paper_title")
            selected_ids = None
            if selected_title:
                selected_ids = [
                    paper["paper_id"]
                    for paper in self.rag_pipeline.retriever.list_papers()
                    if paper.get("paper_title", "").casefold() == str(selected_title).casefold()
                ]
                if not selected_ids:
                    raise ValueError(f"No indexed evaluation paper matches: {selected_title}")

            rag_out = self.rag_pipeline.answer_question(
                question,
                top_k=top_k,
                use_reranker=use_reranker,
                paper_ids=selected_ids,
            )

            answer = str(rag_out["answer"])
            predicted_insufficient = bool(rag_out["insufficient_evidence"])
            sources = list(rag_out.get("sources") or [])
            citations = [str(s.get("citation_tag", "")) for s in sources]

            if expected_insufficient:
                # For negative-control questions, measure abstention accuracy & faithfulness
                abstention_ok = predicted_insufficient is True
                faithfulness = 1.0 if abstention_ok else 0.0
                relevance = 1.0 if abstention_ok else 0.0
                ctx_precision = 1.0 if abstention_ok else 0.0
                citation_valid = True
            else:
                abstention_ok = None
                faithfulness = self._judge_faithfulness(answer, sources)
                relevance = self._judge_answer_relevance(question, answer, ground_truth)
                ctx_precision = self._judge_context_precision(question, ground_truth, sources)
                citation_valid = self._check_citation_compliance(answer, citations)

            results.append(
                EvalCaseResult(
                    case_id=case_id,
                    category=category,
                    question=question,
                    answer=answer,
                    expected_insufficient_evidence=expected_insufficient,
                    predicted_insufficient_evidence=predicted_insufficient,
                    faithfulness=faithfulness,
                    answer_relevance=relevance,
                    context_precision=ctx_precision,
                    citation_valid=citation_valid,
                    abstention_correct=abstention_ok,
                    retrieval_latency_ms=float(rag_out["retrieval_latency_ms"]),
                    generation_latency_ms=float(rag_out["generation_latency_ms"]),
                    total_latency_ms=float(rag_out["total_latency_ms"]),
                    top_retrieved_citations=citations,
                )
            )

        summary = self._summarize_results(results, label=label, top_k=top_k, use_reranker=use_reranker)
        return {
            "summary": summary,
            "cases": [r.to_dict() for r in results],
        }

    def _judge_faithfulness(self, answer: str, sources: list[dict[str, Any]]) -> float:
        if not answer.strip() or not sources:
            return 0.0
        context_text = "\n\n".join(
            f"[Chunk {i}] {s.get('citation_tag', '')}\n{s.get('content', '')}"
            for i, s in enumerate(sources, start=1)
        )
        prompt = (
            "Decompose the ANSWER into atomic factual claims, then verify whether each claim "
            "is strictly supported by the CONTEXT.\n\n"
            f"CONTEXT:\n{context_text}\n\n"
            f"ANSWER:\n{answer}\n\n"
            "Return JSON with `claims` (list of strings), `supported_flags` (matching list of booleans), "
            "and `rationale`."
        )
        raw = self.judge.generate_text(
            prompt,
            model=self.judge_model,
            response_mime_type="application/json",
            response_schema=_FaithfulnessJudgeSchema,
        )
        try:
            parsed = _FaithfulnessJudgeSchema.model_validate(json.loads(raw["text"]))
            flags = parsed.supported_flags
            if parsed.claims and len(flags) != len(parsed.claims):
                flags = flags[: len(parsed.claims)]
            return compute_faithfulness_score(flags)
        except Exception:
            return 0.0

    def _judge_answer_relevance(
        self, question: str, answer: str, ground_truth: str
    ) -> float:
        if not answer.strip():
            return 0.0
        prompt = (
            "Score how directly, accurately, and completely the GENERATED ANSWER addresses the QUESTION "
            "compared against the REFERENCE GROUND TRUTH. Score from 0.0 (wrong/irrelevant) to 1.0 (complete & accurate).\n\n"
            f"QUESTION:\n{question}\n\n"
            f"REFERENCE GROUND TRUTH:\n{ground_truth}\n\n"
            f"GENERATED ANSWER:\n{answer}"
        )
        raw = self.judge.generate_text(
            prompt,
            model=self.judge_model,
            response_mime_type="application/json",
            response_schema=_RelevanceJudgeSchema,
        )
        try:
            parsed = _RelevanceJudgeSchema.model_validate(json.loads(raw["text"]))
            return round(max(0.0, min(1.0, float(parsed.score))), 4)
        except Exception:
            return 0.0

    def _judge_context_precision(
        self,
        question: str,
        ground_truth: str,
        sources: list[dict[str, Any]],
    ) -> float:
        if not sources:
            return 0.0
        chunks_block = "\n\n".join(
            f"CHUNK {i} ({s.get('citation_tag', '')}):\n{s.get('content', '')}"
            for i, s in enumerate(sources, start=1)
        )
        prompt = (
            f"For each of the {len(sources)} retrieved chunks below (in exact order 1..{len(sources)}), "
            "determine whether the chunk contains useful evidence for answering the QUESTION "
            "and verifying the REFERENCE GROUND TRUTH.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"REFERENCE GROUND TRUTH:\n{ground_truth}\n\n"
            f"RETRIEVED CHUNKS:\n{chunks_block}\n\n"
            f"Return JSON with `chunk_relevances` containing exactly {len(sources)} booleans."
        )
        raw = self.judge.generate_text(
            prompt,
            model=self.judge_model,
            response_mime_type="application/json",
            response_schema=_ContextPrecisionJudgeSchema,
        )
        try:
            parsed = _ContextPrecisionJudgeSchema.model_validate(json.loads(raw["text"]))
            flags = list(parsed.chunk_relevances)[: len(sources)]
            while len(flags) < len(sources):
                flags.append(False)
            return compute_average_precision(flags)
        except Exception:
            return 0.0

    def _check_citation_compliance(
        self, answer: str, retrieved_tags: list[str]
    ) -> bool:
        if any(tag and tag in answer for tag in retrieved_tags):
            return True
        return bool(_CITATION_PATTERN.search(answer))

    def _summarize_results(
        self,
        results: list[EvalCaseResult],
        *,
        label: str,
        top_k: int,
        use_reranker: bool,
    ) -> dict[str, Any]:
        answerable = [r for r in results if not r.expected_insufficient_evidence]
        neg_controls = [r for r in results if r.expected_insufficient_evidence]

        def _mean(vals: list[float]) -> float:
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        latencies = sorted(r.total_latency_ms for r in results)
        p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies))) if latencies else 0

        return {
            "configuration": label,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "total_cases": len(results),
            "answerable_cases": len(answerable),
            "negative_control_cases": len(neg_controls),
            "top_k": top_k,
            "use_reranker": use_reranker,
            "faithfulness": _mean([r.faithfulness for r in answerable]),
            "answer_relevance": _mean([r.answer_relevance for r in answerable]),
            "context_precision": _mean([r.context_precision for r in answerable]),
            "citation_compliance_rate": _mean(
                [1.0 if r.citation_valid else 0.0 for r in answerable]
            ),
            "abstention_accuracy": _mean(
                [1.0 if r.abstention_correct else 0.0 for r in neg_controls]
            )
            if neg_controls
            else None,
            "mean_retrieval_latency_ms": _mean([r.retrieval_latency_ms for r in results]),
            "mean_total_latency_ms": _mean([r.total_latency_ms for r in results]),
            "p95_total_latency_ms": round(latencies[p95_idx], 2) if latencies else 0.0,
        }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render evaluation JSON into a portfolio-ready Markdown benchmark table."""
    runs: list[dict[str, Any]] = report.get("runs", [])
    lines = [
        "# Scientific Paper RAG — Automated Evaluation Benchmark",
        "",
        f"- **Generated (UTC):** {report.get('generated_at_utc', '')}",
        f"- **Dataset Size:** {report.get('dataset_size', 0)} scientific Q&A pairs",
        f"- **Generation Model:** `{report.get('generation_model', '')}`",
        f"- **Judge Model:** `{report.get('eval_model', '')}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Configuration | Faithfulness | Answer Relevance | Context Precision@K | Citation Rate | Abstention Acc. | Mean Latency (ms) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for run in runs:
        s = run["summary"]
        abst = f"{s['abstention_accuracy']:.2%}" if s.get("abstention_accuracy") is not None else "N/A"
        lines.append(
            f"| {s['configuration']} | {s['faithfulness']:.3f} | {s['answer_relevance']:.3f} | "
            f"{s['context_precision']:.3f} | {s['citation_compliance_rate']:.1%} | {abst} | "
            f"{s['mean_total_latency_ms']:.0f} |"
        )

    if runs:
        lines.extend(["", "## Per-Question Breakdown (Primary Run)", ""])
        lines.append("| Case ID | Category | Faithfulness | Relevance | Context Prec. | Citation OK |")
        lines.append("| --- | --- | :---: | :---: | :---: | :---: |")
        for case in runs[0].get("cases", []):
            lines.append(
                f"| `{case['case_id']}` | {case['category']} | {case['faithfulness']:.2f} | "
                f"{case['answer_relevance']:.2f} | {case['context_precision']:.2f} | "
                f"{'Yes' if case['citation_valid'] else 'No'} |"
            )

    return "\n".join(lines) + "\n"
