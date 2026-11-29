"""Reproducible, corpus-isolated evaluation for the scientific paper RAG system."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import re
import time
from typing import Any

from pydantic import BaseModel, Field

from backend.core.rag_pipeline import ScientificRAGPipeline, TextGeneratorProtocol
from backend.core.stage_instrumentation import timed_stage
from evaluation.stage_trace import StageTrace


class _GenerationJudgeSchema(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    correctness: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


_CITATION_PATTERN = re.compile(
    r"\[[^\[\]]+,\s*[^\[\]]+,\s*Pages?\s*\d+(?:-\d+)?\]"
)
_BRACKETED_REFERENCE = re.compile(r"\[[^\[\]]+\]")
_SECTION_PREFIX = re.compile(r"^\s*(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+")


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    """Linear-interpolated percentile; unavailable when no samples exist."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 2)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 2)


def _bootstrap_percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    value = ordered[lower]
    if lower != upper:
        value += (ordered[upper] - value) * (position - lower)
    return round(value, 4)


def _normalise_section(section: str) -> str:
    value = _SECTION_PREFIX.sub("", section.casefold()).strip()
    return re.sub(r"\s+", " ", value)


def _binary_ndcg(relevances: list[bool], ideal_count: int, k: int) -> float:
    ranked = relevances[:k]
    dcg = sum(
        (1.0 / math.log2(rank + 1))
        for rank, relevant in enumerate(ranked, start=1)
        if relevant
    )
    ideal = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, min(ideal_count, k) + 1)
    )
    return round(dcg / ideal, 4) if ideal else 0.0


def _retrieval_metrics(
    results: list[dict[str, Any]],
    gold_chunk_ids: set[str],
    k: int,
) -> dict[str, float]:
    retrieved_ids = [str(item.get("chunk_id", "")) for item in results[:k]]
    relevances = [chunk_id in gold_chunk_ids for chunk_id in retrieved_ids]
    relevant_found = sum(relevances)
    first_relevant = next(
        (rank for rank, relevant in enumerate(relevances, start=1) if relevant),
        None,
    )
    return {
        "recall_at_k": round(relevant_found / len(gold_chunk_ids), 4)
        if gold_chunk_ids
        else 0.0,
        "precision_at_k": round(relevant_found / k, 4) if k else 0.0,
        "mrr": round(1.0 / first_relevant, 4) if first_relevant else 0.0,
        "ndcg_at_k": _binary_ndcg(relevances, len(gold_chunk_ids), k),
    }


def _citation_metrics(
    answer: str,
    sources: list[dict[str, Any]],
    expected_sections: str | list[str] | None,
) -> dict[str, float]:
    cited_tags = _BRACKETED_REFERENCE.findall(answer)
    source_tags = {
        str(source.get("citation_tag", ""))
        for source in sources
        if source.get("citation_tag")
    }
    valid_tags = [
        tag
        for tag in cited_tags
        if tag in source_tags and _CITATION_PATTERN.fullmatch(tag)
    ]
    section_labels = (
        {expected_sections}
        if isinstance(expected_sections, str)
        else set(expected_sections or [])
    )
    normalized_sections = {_normalise_section(section) for section in section_labels}
    relevant_tags = {
        str(source.get("citation_tag", ""))
        for source in sources
        if normalized_sections
        and _normalise_section(str(source.get("section", "")))
        in normalized_sections
    }
    precise_tags = [tag for tag in valid_tags if tag in relevant_tags]
    masked_answer = _BRACKETED_REFERENCE.sub(" CITATION ", answer)
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", masked_answer)
        if part.strip()
    ]
    covered_sentences = sum(1 for sentence in sentences if "CITATION" in sentence)
    return {
        "citation_precision": round(len(precise_tags) / len(cited_tags), 4)
        if cited_tags
        else 0.0,
        "citation_coverage": round(covered_sentences / len(sentences), 4)
        if sentences
        else 0.0,
        "citation_validity": round(len(valid_tags) / len(cited_tags), 4)
        if cited_tags
        else 0.0,
    }


def _failed_case(
    item: dict[str, Any],
    *,
    configuration: str,
    error: Exception,
    failure_stage: str = "evaluation",
    trace: StageTrace | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    evidence_status = str(
        item.get(
            "evidence_status",
            "unanswerable"
            if item.get("expected_insufficient_evidence", False)
            else "complete",
        )
    )
    expected_insufficient = evidence_status != "complete"
    expected_section = item.get("expected_section")
    expected_sections = list(
        item.get("expected_sections") or ([expected_section] if expected_section else [])
    )
    relevant_ids = list(item.get("relevant_chunk_ids") or [])
    events = trace.events if trace is not None else []
    failure = trace.first_failure() if trace is not None else None
    completed_retrieval = trace.latest("retrieval_result") if trace is not None else None
    result_event = (
        completed_retrieval or trace.latest("retrieval_candidates")
        if trace is not None
        else None
    )
    sources = (
        list(result_event["details"].get("sources") or [])
        if result_event is not None
        else []
    )
    ids = (
        [str(source.get("chunk_id", "")) for source in sources]
        if sources
        else list(result_event["details"].get("retrieved_chunk_ids") or [])
        if result_event is not None
        else []
    )
    retrieval_stage = trace.latest("retrieval") if trace is not None else None
    generation_stage = trace.latest("groq_generation") if trace is not None else None
    retrieval_succeeded = (
        completed_retrieval is not None and completed_retrieval["status"] == "ok"
    )
    expected_ids = set(relevant_ids)
    retrieval = (
        _retrieval_metrics(
            [{"chunk_id": chunk_id} for chunk_id in ids[:top_k]],
            expected_ids,
            top_k,
        )
        if retrieval_succeeded and expected_ids
        else {
            "recall_at_k": None,
            "precision_at_k": None,
            "mrr": None,
            "ndcg_at_k": None,
        }
    )
    failure_stages = [
        {"stage": event["stage"], "error": event.get("error")}
        for event in events
        if event["status"] == "failed"
    ]
    if not failure_stages:
        failure_stages.append({
            "stage": failure["stage"] if failure else failure_stage,
            "error": f"{type(error).__name__}: {error}",
        })
    return {
        "configuration": configuration,
        "case_id": str(item.get("id", "")),
        "category": str(item.get("category", "general")),
        "evidence_status": evidence_status,
        "expected_insufficient_evidence": expected_insufficient,
        "predicted_insufficient_evidence": None,
        "expected_section": expected_section,
        "expected_sections": expected_sections,
        "relevant_chunk_ids": relevant_ids,
        "retrieval_labeled": evidence_status != "unanswerable" and bool(relevant_ids or expected_section),
        **retrieval,
        "faithfulness": None,
        "answer_relevancy": None,
        "correctness": None,
        "judge_rationale": None,
        "judge_error": None,
        "citation_precision": None,
        "citation_coverage": None,
        "citation_validity": None,
        "abstention_correct": None,
        "true_abstention_rate": None,
        "false_abstention_rate": None,
        "partial_abstention_rate": None,
        "answerable_question_coverage": None,
        "question": str(item.get("question", "")),
        "ground_truth": str(item.get("ground_truth", "")),
        "answer": "",
        "retrieved_chunk_ids": ids,
        "retrieved_citations": [
            str(source.get("citation_tag", "")) for source in sources
        ],
        "retrieval_latency_ms": (
            retrieval_stage["duration_ms"] if retrieval_stage else None
        ),
        "generation_latency_ms": (
            generation_stage["duration_ms"] if generation_stage else None
        ),
        "total_latency_ms": sum(
            event["duration_ms"] or 0.0
            for event in (retrieval_stage, generation_stage)
            if event
        ) if retrieval_stage or generation_stage else None,
        "prompt_tokens": None,
        "output_tokens": None,
        "status": "failed",
        "failure_stage": failure["stage"] if failure else failure_stage,
        "failure_stages": failure_stages,
        "stages": events,
        "retrieval_success": retrieval_succeeded,
        "generation_success": False,
        "judge_success": False,
        "operational_success": False,
        "error": f"{type(error).__name__}: {error}",
    }


class ComprehensiveRAGEvaluator:
    """Evaluate retrieval, generation, citations, abstention, and performance."""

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

    def _gold_chunk_ids(self, expected_section: str | None) -> set[str]:
        if not expected_section:
            return set()
        snapshot = self.rag_pipeline.retriever.collection.get(include=["metadatas"])
        ids = snapshot.get("ids") or []
        metadatas = snapshot.get("metadatas") or []
        return {
            str(chunk_id)
            for chunk_id, metadata in zip(ids, metadatas)
            if _normalise_section(str((metadata or {}).get("section", "")))
            == _normalise_section(expected_section)
        }

    def _judge_generation(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        sources: list[dict[str, Any]],
        *,
        stage_recorder: StageTrace | None = None,
    ) -> dict[str, Any]:
        context = "\n\n".join(
            f"{source.get('citation_tag', '')}\n{source.get('content', '')}"
            for source in sources
        )
        prompt = (
            "Act as a strict, independent evaluator. Do not assume the generated answer is correct "
            "because it resembles the reference. Score each dimension from 0.0 to 1.0 using these "
            "anchors: 0.0 = wholly wrong/unsupported; 0.25 = mostly wrong; 0.5 = partially correct "
            "or incomplete; 0.75 = mostly correct with a material omission/error; 1.0 = fully "
            "correct and complete with no material omission or unsupported claim. Use intermediate "
            "values when justified. Faithfulness is supported factual claims divided by all factual "
            "claims; answer relevancy is directness and completeness for the question; correctness "
            "is agreement with the reference without unsupported facts. Identify omissions, "
            "unsupported assertions, and contradictions in the rationale. Return JSON matching "
            "the schema.\n\n"
            f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{ground_truth}\n\n"
            f"RETRIEVED CONTEXT:\n{context}\n\nGENERATED ANSWER:\n{answer}"
        )
        judge_details = {
            "model": self.judge_model,
            "temperature": getattr(self.judge, "temperature", None),
            "response_schema": _GenerationJudgeSchema.__name__,
        }
        if stage_recorder is not None:
            judge_details.update({
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "schema_sha256": hashlib.sha256(
                    json.dumps(
                        _GenerationJudgeSchema.model_json_schema(),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            })
        with timed_stage(
            stage_recorder,
            "llm_judging",
            details=judge_details,
        ):
            raw = self.judge.generate_text(
                prompt,
                model=self.judge_model,
                response_mime_type="application/json",
                response_schema=_GenerationJudgeSchema,
            )
        with timed_stage(
            stage_recorder,
            "judge_json_validation",
            details={"schema": _GenerationJudgeSchema.__name__},
        ):
            parsed = _GenerationJudgeSchema.model_validate(json.loads(raw["text"]))
        return {
            "faithfulness": round(parsed.faithfulness, 4),
            "answer_relevancy": round(parsed.answer_relevancy, 4),
            "correctness": round(parsed.correctness, 4),
            "judge_rationale": parsed.rationale,
        }

    def evaluate_case(
        self,
        item: dict[str, Any],
        *,
        top_k: int,
        retrieval_mode: str,
        use_reranker: bool,
        configuration: str,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        rerank_top_n: int = 15,
    ) -> dict[str, Any]:
        question = str(item["question"])
        expected_section = item.get("expected_section")
        expected_sections = list(
            item.get("expected_sections")
            or ([expected_section] if expected_section else [])
        )
        evidence_status = str(
            item.get(
                "evidence_status",
                "unanswerable"
                if item.get("expected_insufficient_evidence", False)
                else "complete",
            )
        )
        expected_insufficient = evidence_status != "complete"
        trace = StageTrace()
        rag_error: Exception | None = None
        rag_call_started = time.perf_counter()
        try:
            rag_out = self.rag_pipeline.answer_question(
                question,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                use_reranker=use_reranker,
                dense_top_k=dense_top_k,
                bm25_top_k=bm25_top_k,
                rerank_top_n=rerank_top_n,
                stage_recorder=trace,
            )
        except Exception as exc:
            rag_error = exc
            rag_out = {}
        rag_call_latency_ms = round(
            (time.perf_counter() - rag_call_started) * 1000,
            2,
        )
        retrieval_event = trace.latest("retrieval_result")
        partial_retrieval_event = retrieval_event or trace.latest("retrieval_candidates")
        sources = (
            list(rag_out.get("sources") or [])
            if rag_error is None
            else list(partial_retrieval_event["details"].get("sources") or [])
            if partial_retrieval_event is not None
            else []
        )
        answer = str(rag_out.get("answer", ""))
        annotated_ids = {str(cid) for cid in item.get("relevant_chunk_ids", [])}
        gold_chunk_ids = set(annotated_ids)
        if (
            not gold_chunk_ids
            and expected_sections
            and hasattr(self.rag_pipeline, "retriever")
        ):
            for section in expected_sections:
                gold_chunk_ids.update(self._gold_chunk_ids(str(section)))
        retrieval_success = (
            rag_error is None
            or retrieval_event is not None
            and retrieval_event["status"] == "ok"
        )
        retrieval = (
            _retrieval_metrics(sources, gold_chunk_ids, top_k)
            if retrieval_success
            and evidence_status != "unanswerable"
            and gold_chunk_ids
            else {
                "recall_at_k": None,
                "precision_at_k": None,
                "mrr": None,
                "ndcg_at_k": None,
            }
        )
        judge_error = None
        judge_success = evidence_status == "unanswerable"
        if evidence_status == "unanswerable":
            generation = {
                "faithfulness": None,
                "answer_relevancy": None,
                "correctness": None,
                "judge_rationale": None,
            }
        elif rag_error is not None:
            generation = {
                "faithfulness": None,
                "answer_relevancy": None,
                "correctness": None,
                "judge_rationale": None,
            }
        elif self.judge is None:
            generation = {
                "faithfulness": None,
                "answer_relevancy": None,
                "correctness": None,
                "judge_rationale": None,
            }
            judge_error = "No judge generator is configured."
        else:
            try:
                generation = self._judge_generation(
                    question,
                    str(item["ground_truth"]),
                    answer,
                    sources,
                    stage_recorder=trace,
                )
                judge_success = True
            except Exception as exc:
                generation = {
                    "faithfulness": None,
                    "answer_relevancy": None,
                    "correctness": None,
                    "judge_rationale": None,
                }
                judge_error = f"{type(exc).__name__}: {exc}"
        citations = (
            _citation_metrics(answer, sources, expected_sections)
            if evidence_status != "unanswerable" and rag_error is None
            else {
                "citation_precision": None,
                "citation_coverage": None,
                "citation_validity": None,
            }
        )
        predicted_insufficient = (
            bool(rag_out.get("insufficient_evidence", False))
            if rag_error is None
            else None
        )
        failure_events = [
            event for event in trace.events if event["status"] == "failed"
        ]
        failure_stage = (
            failure_events[0]["stage"]
            if failure_events
            else "evaluation"
            if rag_error is not None
            else "llm_judging"
            if judge_error
            else None
        )
        retrieval_stage = trace.latest("retrieval")
        generation_stage = trace.latest("groq_generation")
        retrieval_latency = rag_out.get("retrieval_latency_ms")
        if retrieval_latency is None and retrieval_stage is not None:
            retrieval_latency = retrieval_stage["details"].get(
                "retrieval_latency_ms", retrieval_stage["duration_ms"]
            )
        generation_latency = rag_out.get("generation_latency_ms")
        if generation_latency is None and generation_stage is not None:
            generation_latency = generation_stage["duration_ms"]
        total_latency = rag_out.get("total_latency_ms")
        if rag_error is not None:
            total_latency = rag_call_latency_ms
        elif total_latency is None and (retrieval_latency is not None or generation_latency is not None):
            total_latency = sum(
                float(value or 0.0)
                for value in (retrieval_latency, generation_latency)
            )
        generation_success = rag_error is None
        operational_success = (
            generation_success
            and not failure_events
            and (evidence_status == "unanswerable" or judge_success)
        )
        if rag_error is not None:
            status = "failed"
        elif judge_error:
            status = "judge_failed"
        elif failure_events:
            status = "partial_failure"
        else:
            status = "ok"
        failure_stages = [
            {"stage": event["stage"], "error": event.get("error")}
            for event in failure_events
        ]
        if rag_error is not None and not failure_stages:
            failure_stages.append({"stage": failure_stage or "evaluation", "error": str(rag_error)})
        if judge_error and not any(
            failure["stage"] in {"llm_judging", "judge_json_validation"}
            for failure in failure_stages
        ):
            failure_stages.append({"stage": "llm_judging", "error": judge_error})
        return {
            "configuration": configuration,
            "case_id": str(item["id"]),
            "category": str(item.get("category", "general")),
            "evidence_status": evidence_status,
            "expected_insufficient_evidence": expected_insufficient,
            "expected_section": expected_section,
            "expected_sections": expected_sections,
            "relevant_chunk_ids": sorted(gold_chunk_ids),
            "retrieval_labeled": evidence_status != "unanswerable" and bool(gold_chunk_ids),
            "predicted_insufficient_evidence": predicted_insufficient,
            **retrieval,
            **generation,
            **citations,
            "judge_error": judge_error,
            "abstention_correct": (
                predicted_insufficient == expected_insufficient
                if predicted_insufficient is not None
                else None
            ),
            "true_abstention_rate": (
                1.0 if predicted_insufficient else 0.0
            ) if evidence_status == "unanswerable" and predicted_insufficient is not None else None,
            "false_abstention_rate": (
                1.0 if predicted_insufficient else 0.0
            ) if evidence_status == "complete" and predicted_insufficient is not None else None,
            "partial_abstention_rate": (
                1.0 if predicted_insufficient else 0.0
            ) if evidence_status == "partial" and predicted_insufficient is not None else None,
            "answerable_question_coverage": (
                1.0
                if not predicted_insufficient and bool(answer.strip())
                else 0.0
            ) if evidence_status != "unanswerable" and predicted_insufficient is not None else None,
            "question": question,
            "ground_truth": str(item.get("ground_truth", "")),
            "answer": answer,
            "retrieved_chunk_ids": [str(source.get("chunk_id", "")) for source in sources],
            "retrieved_citations": [str(source.get("citation_tag", "")) for source in sources],
            "retrieval_latency_ms": (
                float(retrieval_latency) if retrieval_latency is not None else None
            ),
            "generation_latency_ms": (
                float(generation_latency) if generation_latency is not None else None
            ),
            "total_latency_ms": float(total_latency) if total_latency is not None else None,
            "prompt_tokens": rag_out.get("prompt_tokens"),
            "output_tokens": rag_out.get("output_tokens"),
            "status": status,
            "failure_stage": failure_stage,
            "failure_stages": failure_stages,
            "stages": trace.events,
            "retrieval_success": retrieval_success,
            "generation_success": generation_success,
            "judge_success": judge_success,
            "operational_success": operational_success,
            "error": (
                f"{type(rag_error).__name__}: {rag_error}"
                if rag_error is not None
                else judge_error
                or (failure_events[0].get("error") if failure_events else None)
            ),
        }

    def evaluate_dataset(
        self,
        dataset: list[dict[str, Any]],
        *,
        top_k: int,
        retrieval_mode: str,
        use_reranker: bool,
        configuration: str,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        rerank_top_n: int = 15,
    ) -> dict[str, Any]:
        cases = []
        for item in dataset:
            cases.append(
                self.evaluate_case_safe(
                    item,
                    top_k=top_k,
                    retrieval_mode=retrieval_mode,
                    use_reranker=use_reranker,
                    configuration=configuration,
                    dense_top_k=dense_top_k,
                    bm25_top_k=bm25_top_k,
                    rerank_top_n=rerank_top_n,
                )
            )
        return self.summarize_cases(
            cases,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            use_reranker=use_reranker,
            configuration=configuration,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k,
            rerank_top_n=rerank_top_n,
        )

    def evaluate_case_safe(
        self,
        item: dict[str, Any],
        *,
        top_k: int,
        retrieval_mode: str,
        use_reranker: bool,
        configuration: str,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        rerank_top_n: int = 15,
    ) -> dict[str, Any]:
        try:
            return self.evaluate_case(
                item,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                use_reranker=use_reranker,
                configuration=configuration,
                dense_top_k=dense_top_k,
                bm25_top_k=bm25_top_k,
                rerank_top_n=rerank_top_n,
            )
        except Exception as exc:
            return _failed_case(
                item,
                configuration=configuration,
                error=exc,
                failure_stage="evaluation",
                top_k=top_k,
            )

    def summarize_cases(
        self,
        cases: list[dict[str, Any]],
        *,
        top_k: int,
        retrieval_mode: str,
        use_reranker: bool,
        configuration: str,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        rerank_top_n: int = 15,
    ) -> dict[str, Any]:
        complete = [case for case in cases if case["evidence_status"] == "complete"]
        partial = [case for case in cases if case["evidence_status"] == "partial"]
        unanswerable = [
            case for case in cases if case["evidence_status"] == "unanswerable"
        ]
        answerable = complete + partial
        labeled_retrieval = [
            case for case in cases
            if case["retrieval_labeled"]
            and case["recall_at_k"] is not None
        ]
        judged_cases = [
            case for case in answerable if case["correctness"] is not None
        ]
        retrieval_timed = [
            case for case in cases if case["retrieval_latency_ms"] is not None
        ]
        generation_timed = [
            case for case in cases if case["generation_latency_ms"] is not None
        ]
        total_timed = [
            case for case in cases if case["total_latency_ms"] is not None
        ]
        failure_report = [
            {
                "case_id": case["case_id"],
                "stage": failure["stage"],
                "error": failure.get("error"),
            }
            for case in cases
            for failure in case.get("failure_stages", [])
        ]
        operational_successes = sum(
            bool(case["operational_success"]) for case in cases
        )
        failure_stage_counts: dict[str, int] = {}
        for failure in failure_report:
            stage = str(failure["stage"])
            failure_stage_counts[stage] = failure_stage_counts.get(stage, 0) + 1
        retrieval_metrics = {
            "labeled_cases": sum(
                case["retrieval_labeled"] for case in cases
            ),
            "evaluated_cases": len(labeled_retrieval),
            "recall_at_k": _mean(
                [float(case["recall_at_k"]) for case in labeled_retrieval]
            ),
            "precision_at_k": _mean(
                [float(case["precision_at_k"]) for case in labeled_retrieval]
            ),
            "mrr": _mean([float(case["mrr"]) for case in labeled_retrieval]),
            "ndcg_at_k": _mean(
                [float(case["ndcg_at_k"]) for case in labeled_retrieval]
            ),
        }
        generation_metrics = {
            "judged_cases": len(judged_cases),
            "faithfulness": _mean(
                [float(case["faithfulness"]) for case in judged_cases]
            ),
            "answer_relevancy": _mean(
                [float(case["answer_relevancy"]) for case in judged_cases]
            ),
            "correctness": _mean(
                [float(case["correctness"]) for case in judged_cases]
            ),
        }
        operational_metrics = {
            "planned_cases": len(cases),
            "retrieval_successes": sum(bool(case["retrieval_success"]) for case in cases),
            "generation_successes": sum(bool(case["generation_success"]) for case in cases),
            "judge_successes": sum(bool(case["judge_success"]) for case in cases),
            "operational_successes": operational_successes,
            "operational_success_rate": (
                round(operational_successes / len(cases), 4) if cases else None
            ),
            "operational_failures": len(cases) - operational_successes,
            "failure_stage_counts": failure_stage_counts,
            "failure_report": failure_report,
        }
        citation_metrics = {
            "evaluated_cases": sum(
                case["citation_precision"] is not None for case in answerable
            ),
            "citation_precision": _mean([
                float(case["citation_precision"])
                for case in answerable
                if case["citation_precision"] is not None
            ]),
            "citation_coverage": _mean([
                float(case["citation_coverage"])
                for case in answerable
                if case["citation_coverage"] is not None
            ]),
            "citation_validity": _mean([
                float(case["citation_validity"])
                for case in answerable
                if case["citation_validity"] is not None
            ]),
        }
        abstention_metrics = {
            "unanswerable_cases_evaluated": sum(
                case["true_abstention_rate"] is not None for case in unanswerable
            ),
            "complete_cases_evaluated": sum(
                case["false_abstention_rate"] is not None for case in complete
            ),
            "partial_cases_evaluated": sum(
                case["partial_abstention_rate"] is not None for case in partial
            ),
            "true_abstention_rate": _mean([
                float(case["true_abstention_rate"])
                for case in unanswerable if case["true_abstention_rate"] is not None
            ]),
            "false_abstention_rate": _mean([
                float(case["false_abstention_rate"])
                for case in complete if case["false_abstention_rate"] is not None
            ]),
            "partial_abstention_rate": _mean([
                float(case["partial_abstention_rate"])
                for case in partial if case["partial_abstention_rate"] is not None
            ]),
        }
        flashrank_timing: dict[str, Any] = {}
        for stage_name in (
            "reranker_initialization",
            "flashrank_tokenization",
            "flashrank_onnx_inference",
            "flashrank_rerank_total",
        ):
            samples_for_stage = [
                float(event["duration_ms"])
                for case in cases
                for event in case.get("stages", [])
                if event["stage"] == stage_name
                and event["duration_ms"] is not None
                and not event["details"].get("memory_cache_hit")
            ]
            flashrank_timing[stage_name] = {
                "sample_count": len(samples_for_stage),
                "mean_ms": _mean(samples_for_stage),
                "p95_ms": _percentile(samples_for_stage, 0.95),
            }
        prompt_token_values = [
            int(case["prompt_tokens"])
            for case in cases
            if case["prompt_tokens"] is not None
        ]
        output_token_values = [
            int(case["output_tokens"])
            for case in cases
            if case["output_tokens"] is not None
        ]
        total_token_values = [
            int(case["prompt_tokens"]) + int(case["output_tokens"])
            for case in cases
            if case["prompt_tokens"] is not None
            and case["output_tokens"] is not None
        ]
        return {
            "configuration": configuration,
            "retrieval_mode": retrieval_mode,
            "use_reranker": use_reranker,
            "top_k": top_k,
            "dense_top_k": dense_top_k,
            "bm25_top_k": bm25_top_k,
            "rerank_top_n": rerank_top_n,
            "cases": cases,
            "summary": {
                "configuration": configuration,
                "total_cases": len(cases),
                "failed_cases": sum(
                    case["status"] in {"failed", "partial_failure"} for case in cases
                ),
                "failed_case_ids": [
                    case["case_id"]
                    for case in cases
                    if case["status"] in {"failed", "partial_failure"}
                ],
                "judge_failed_cases": sum(
                    case["status"] == "judge_failed" for case in cases
                ),
                "judge_failed_case_ids": [
                    case["case_id"] for case in cases if case["status"] == "judge_failed"
                ],
                "failure_stage_counts": failure_stage_counts,
                "answerable_cases": len(answerable),
                "complete_cases": len(complete),
                "partial_cases": len(partial),
                "unanswerable_cases": len(unanswerable),
                "negative_control_cases": len(unanswerable),
                "retrieval_labeled_cases": sum(
                    case["retrieval_labeled"] for case in cases
                ),
                "retrieval_evaluated_cases": len(labeled_retrieval),
                **retrieval_metrics,
                **generation_metrics,
                "judge_ceiling_rate": _mean(
                    [
                        1.0 if case["correctness"] >= 0.99 else 0.0
                        for case in judged_cases
                    ]
                ),
                "judge_scored_cases": len(judged_cases),
                "citation_precision": _mean(
                    [
                        case["citation_precision"]
                        for case in answerable if case["citation_precision"] is not None
                    ]
                ),
                "citation_coverage": _mean(
                    [
                        case["citation_coverage"]
                        for case in answerable if case["citation_coverage"] is not None
                    ]
                ),
                "citation_validity": _mean(
                    [
                        case["citation_validity"]
                        for case in answerable if case["citation_validity"] is not None
                    ]
                ),
                "true_abstention_rate": _mean(
                    [case["true_abstention_rate"] for case in unanswerable
                     if case["true_abstention_rate"] is not None]
                ),
                "false_abstention_rate": _mean(
                    [case["false_abstention_rate"] for case in complete
                     if case["false_abstention_rate"] is not None]
                ),
                "partial_abstention_rate": _mean(
                    [case["partial_abstention_rate"] for case in partial
                     if case["partial_abstention_rate"] is not None]
                ),
                "answerable_question_coverage": _mean(
                    [
                        case["answerable_question_coverage"]
                        for case in answerable
                        if case["answerable_question_coverage"] is not None
                    ]
                ),
                "mean_retrieval_latency_ms": _mean(
                    [case["retrieval_latency_ms"] for case in retrieval_timed]
                ),
                "p95_retrieval_latency_ms": _percentile(
                    [case["retrieval_latency_ms"] for case in retrieval_timed], 0.95
                ),
                "mean_generation_latency_ms": _mean(
                    [case["generation_latency_ms"] for case in generation_timed]
                ),
                "p95_generation_latency_ms": _percentile(
                    [case["generation_latency_ms"] for case in generation_timed], 0.95
                ),
                "mean_total_latency_ms": _mean(
                    [case["total_latency_ms"] for case in total_timed]
                ),
                "p95_total_latency_ms": _percentile(
                    [case["total_latency_ms"] for case in total_timed], 0.95
                ),
                "prompt_tokens": sum(prompt_token_values) if prompt_token_values else None,
                "output_tokens": sum(output_token_values) if output_token_values else None,
                "total_tokens": sum(total_token_values) if total_token_values else None,
                "token_measurement_cases": len(total_token_values),
                "retrieval_latency_sample_count": len(retrieval_timed),
                "generation_latency_sample_count": len(generation_timed),
                "total_latency_sample_count": len(total_timed),
                "retrieval_quality": retrieval_metrics,
                "generation_quality": generation_metrics,
                "judge_metrics": {
                    "scored_cases": len(judged_cases),
                    "ceiling_rate": _mean([
                        1.0 if case["correctness"] >= 0.99 else 0.0
                        for case in judged_cases
                    ]),
                },
                "citation_quality": citation_metrics,
                "abstention_quality": abstention_metrics,
                "operational": operational_metrics,
                "flashrank_timing": flashrank_timing,
            },
        }


def paired_bootstrap_comparison(
    runs: list[dict[str, Any]],
    *,
    metrics: list[str],
    samples: int = 2000,
    seed: int = 20250308,
) -> dict[str, Any]:
    """Bootstrap paired metrics without treating unavailable quality as zero."""
    if samples <= 0:
        raise ValueError("Bootstrap sample count must be positive.")
    if not runs:
        return {"seed": seed, "samples": samples, "metrics": {}}
    metric_results: dict[str, Any] = {}
    planned_ids = sorted({
        str(case["case_id"])
        for run in runs
        for case in run["cases"]
    })
    for metric in metrics:
        is_operational = metric == "operational_success"
        indexes: list[dict[str, float]] = []
        available_counts: dict[str, int] = {}
        for run in runs:
            values = {
                str(case["case_id"]): case.get(metric)
                for case in run["cases"]
            }
            if is_operational:
                index = {
                    case_id: float(bool(values.get(case_id, False)))
                    for case_id in planned_ids
                }
            else:
                index = {
                    case_id: float(value)
                    for case_id, value in values.items()
                    if value is not None
                }
            indexes.append(index)
            available_counts[run["configuration"]] = len(index)
        shared_ids = (
            planned_ids
            if is_operational
            else sorted(set.intersection(*(set(index) for index in indexes)))
        )
        if not shared_ids:
            metric_results[metric] = {
                "comparison_type": "operational" if is_operational else "paired_quality_or_performance",
                "planned_case_count": len(planned_ids),
                "paired_case_count": 0,
                "available_scores_per_configuration": available_counts,
                "configurations": {},
            }
            continue
        rng = random.Random(seed)
        boot_means: list[list[float]] = [[] for _ in runs]
        boot_differences: list[list[float]] = [[] for _ in runs]
        for _ in range(samples):
            selected = [shared_ids[rng.randrange(len(shared_ids))] for _ in shared_ids]
            means = [
                sum(index[case_id] for case_id in selected) / len(selected)
                for index in indexes
            ]
            for index, value in enumerate(means):
                boot_means[index].append(value)
                boot_differences[index].append(value - means[0])
        configurations: dict[str, Any] = {}
        for index, run in enumerate(runs):
            mean_draws = sorted(boot_means[index])
            difference_draws = sorted(boot_differences[index])
            configurations[run["configuration"]] = {
                "mean_ci_95": [
                    _bootstrap_percentile(mean_draws, 0.025),
                    _bootstrap_percentile(mean_draws, 0.975),
                ],
                "paired_difference_vs_baseline_ci_95": [
                    _bootstrap_percentile(difference_draws, 0.025),
                    _bootstrap_percentile(difference_draws, 0.975),
                ],
            }
        metric_results[metric] = {
            "comparison_type": "operational" if is_operational else "paired_quality_or_performance",
            "planned_case_count": len(planned_ids),
            "paired_case_count": len(shared_ids),
            "available_scores_per_configuration": available_counts,
            "baseline_configuration": runs[0]["configuration"],
            "configurations": configurations,
        }
    return {"seed": seed, "samples": samples, "metrics": metric_results}


def write_case_csv(runs: list[dict[str, Any]], path: Path) -> None:
    """Write one row per configuration and evaluation case."""
    rows = [case for run in runs for case in run["cases"]]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(runs: list[dict[str, Any]], path: Path) -> None:
    rows = [run["summary"] for run in runs]
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _svg_chart(
    summaries: list[dict[str, Any]],
    metrics: list[tuple[str, str]],
    title: str,
    path: Path,
) -> None:
    width, height = 1100, 520
    margin_left, margin_bottom = 240, 70
    chart_width, chart_height = width - margin_left - 30, height - 130
    group_width = chart_width / max(1, len(summaries))
    bar_width = max(8, group_width / (len(metrics) + 1))
    colors = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2"]
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" font-size="20" '
        f'font-family="Arial">{title}</text>',
        f'<line x1="{margin_left}" y1="55" x2="{margin_left}" '
        f'y2="{height - margin_bottom}" stroke="#333"/>',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - 30}" '
        f'y2="{height - margin_bottom}" stroke="#333"/>',
    ]
    for metric_index, (key, label) in enumerate(metrics):
        x = 20 + metric_index * 180
        svg.append(
            f'<rect x="{x}" y="{height - 28}" width="12" height="12" fill="{colors[metric_index]}"/>'
            f'<text x="{x + 17}" y="{height - 17}" font-size="12" font-family="Arial">{label}</text>'
        )
    for group_index, summary in enumerate(summaries):
        group_x = margin_left + group_index * group_width
        label = str(summary["configuration"]).replace("&", "&amp;")
        svg.append(
            f'<text x="{group_x + group_width / 2}" y="{height - 48}" '
            f'text-anchor="middle" font-size="11" font-family="Arial" '
            f'transform="rotate(-25 {group_x + group_width / 2},{height - 48})">{label}</text>'
        )
        for metric_index, (key, _) in enumerate(metrics):
            value = summary.get(key)
            if value is None:
                continue
            numeric = max(0.0, min(1.0, float(value)))
            bar_height = numeric * chart_height
            x = group_x + (metric_index + 0.2) * bar_width
            y = height - margin_bottom - bar_height
            svg.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width * 0.7:.1f}" '
                f'height="{bar_height:.1f}" fill="{colors[metric_index]}"/>'
            )
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def write_charts(runs: list[dict[str, Any]], reports_dir: Path) -> list[str]:
    summaries = [run["summary"] for run in runs]
    charts = [
        (
            "retrieval_quality.svg",
            "Retrieval quality",
            [
                ("recall_at_k", "Recall@K"),
                ("precision_at_k", "Precision@K"),
                ("mrr", "MRR"),
                ("ndcg_at_k", "nDCG@K"),
            ],
        ),
        (
            "generation_quality.svg",
            "Generation and citation quality",
            [
                ("faithfulness", "Faithfulness"),
                ("answer_relevancy", "Answer Relevancy"),
                ("correctness", "Correctness"),
                ("citation_precision", "Citation Precision"),
                ("citation_coverage", "Citation Coverage"),
                ("citation_validity", "Citation Validity"),
            ],
        ),
    ]
    reports_dir.mkdir(parents=True, exist_ok=True)
    for filename, title, metrics in charts:
        _svg_chart(summaries, metrics, title, reports_dir / filename)
    _performance_chart(summaries, reports_dir / "system_performance.svg")
    return [filename for filename, _, _ in charts] + ["system_performance.svg"]


def _performance_chart(summaries: list[dict[str, Any]], path: Path) -> None:
    width, height = 1100, 520
    left, bottom = 220, 95
    chart_height = height - 160
    metrics = [
        ("p95_retrieval_latency_ms", "Retrieval P95 (ms)"),
        ("p95_generation_latency_ms", "Generation P95 (ms)"),
        ("p95_total_latency_ms", "Total P95 (ms)"),
    ]
    max_value = max(
        (float(summary.get(key) or 0.0) for summary in summaries for key, _ in metrics),
        default=1.0,
    ) or 1.0
    group_width = (width - left - 30) / max(1, len(summaries))
    bar_width = max(10, group_width / (len(metrics) + 1))
    colors = ["#2563eb", "#16a34a", "#dc2626"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" font-size="20" '
        'font-family="Arial">System latency P95 comparison</text>',
        f'<line x1="{left}" y1="55" x2="{left}" y2="{height - bottom}" stroke="#333"/>',
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - 30}" '
        f'y2="{height - bottom}" stroke="#333"/>',
    ]
    for metric_index, (key, label) in enumerate(metrics):
        x = 20 + metric_index * 190
        parts.append(
            f'<rect x="{x}" y="{height - 28}" width="12" height="12" fill="{colors[metric_index]}"/>'
            f'<text x="{x + 17}" y="{height - 17}" font-size="12" font-family="Arial">{label}</text>'
        )
    for group_index, summary in enumerate(summaries):
        group_x = left + group_index * group_width
        label = str(summary["configuration"]).replace("&", "&amp;")
        for metric_index, (key, _) in enumerate(metrics):
            raw_value = summary.get(key)
            x = group_x + (metric_index + 0.2) * bar_width
            if raw_value is None:
                parts.append(
                    f'<text x="{x:.1f}" y="{height - bottom - 6}" '
                    'font-size="9" font-family="Arial">n/a</text>'
                )
                continue
            value = float(raw_value)
            bar_height = value / max_value * chart_height
            y = height - bottom - bar_height
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width * 0.7:.1f}" '
                f'height="{bar_height:.1f}" fill="{colors[metric_index]}"/>'
                f'<text x="{x:.1f}" y="{max(52, y - 5):.1f}" font-size="9" '
                f'font-family="Arial">{value:.0f}</text>'
            )
        parts.append(
            f'<text x="{group_x + group_width / 2}" y="{height - 48}" '
            f'text-anchor="middle" font-size="11" font-family="Arial">{label}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def render_comprehensive_report(report: dict[str, Any], chart_names: list[str]) -> str:
    def metric(value: Any, precision: int = 3) -> str:
        return "n/a" if value is None else f"{float(value):.{precision}f}"

    failed_count = sum(
        run["summary"].get("operational", {}).get(
            "operational_failures", run["summary"].get("failed_cases", 0)
        )
        for run in report["runs"]
    )
    judge_failed_count = sum(
        run["summary"].get("judge_failed_cases", 0) for run in report["runs"]
    )
    failure_classes = report.get("execution_summary", {}).get("failure_classes", {})
    failure_reasons = report.get("execution_summary", {}).get("failure_reasons", {})
    failure_stage_counts = report.get("execution_summary", {}).get(
        "failure_stage_counts", {}
    )
    unknown_stage_count = failure_stage_counts.get("unattributed", 0)
    if unknown_stage_count:
        failure_status_detail = (
            f"{failed_count} failed case executions; failure stage is unknown for "
            f"{unknown_stage_count} calls"
        )
        judge_failure_detail = "judge-only failure count unavailable"
    else:
        failure_status_detail = (
            f"{failed_count} failed case executions; {judge_failed_count} judge-only failures"
        )
        judge_failure_detail = f"{judge_failed_count} judge-only failures"
    run_status = report.get(
        "benchmark_status",
        "incomplete" if failed_count or judge_failed_count else "complete",
    )
    lines = [
        "# Scientific Paper RAG Comprehensive Evaluation",
        "",
        f"- **Benchmark status:** {run_status.upper()} ({failure_status_detail})",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Dataset:** `{report['dataset_path']}` ({report['dataset_size']} cases)",
        f"- **Top K:** {report['top_k']}",
        "- **Retrieval ground truth:** manually checked `relevant_chunk_ids`; unanswerable cases have no retrieval label and are excluded from ranking metrics.",
        "- **Retrieval relevance unit:** exact annotated chunk IDs. Legacy datasets without chunk IDs fall back to their expected section.",
        "- **Generation/correctness ground truth:** existing dataset `ground_truth`, scored by the configured LLM judge; these scores are model-judged, not human-annotated.",
        "- **Failure handling:** all planned cases remain in per-question output. Retrieval, generation, judge, and operational outcomes are separate; unavailable quality scores remain null. Judge/provider failures do not erase completed retrieval metrics.",
        "- **Isolation:** each configuration uses a fresh temporary Chroma directory and the same verified PDF corpus; evaluation questions/answers are not indexed.",
        "- **Timing protocol:** each configuration receives an untimed warm-up; configurations are evaluated in fixed-seed, per-question shuffled order. Retrieval and generation latency are reported separately.",
        "- **Latency interpretation:** P95 is descriptive for this benchmark's completed requests, not a production-scale load test. Remote API latency and generation can vary.",
        "- **LLM judge saturation:** per-configuration ceiling rate uses successfully judged cases only; rationales and judge errors are retained per question.",
        "- **Bootstrap method:** quality intervals use only valid matched scores; operational-success intervals include every planned case. Sample sizes are reported per metric.",
        f"- **Dataset SHA-256:** `{report['dataset_sha256']}`",
        f"- **Corpus manifest:** `{json.dumps(report['corpus_manifest'], ensure_ascii=False)}`",
        "",
        "## Measured results and limitations",
        "",
        "Measured results are the observed per-configuration metrics, stage traces, failures, latency, and token counts reported below and in the JSON/CSV artifacts. Quality and operational-success comparisons use separate denominators.",
        "",
        "Limitations: the source corpus is a single small PDF with "
        f"{sum(int(item['chunk_count']) for item in report['corpus_manifest'])} parsed chunks. "
        "Questions necessarily reuse evidence chunks, so this is not evidence of broad-domain generalization. "
        "Answer quality and citations are not independently human-scored; judge scores remain model judgments. "
        "External model outputs and network latency are not bitwise reproducible.",
        "",
        "## LLM-judge saturation analysis",
        "",
        "The ceiling rate below is computed only from successfully judged answerable cases. "
        "A high rate is not proof of high general quality: most questions have short, directly "
        "verifiable answers and the corpus contains only seven chunks. The strict anchored rubric "
        "requires omissions and unsupported statements to reduce scores, but the judge remains a "
        "model and can still be lenient. Compare its rationales in `comprehensive_cases.csv`.",
        "",
        "## Execution failures",
        "",
        f"Observed failure classes: `{json.dumps(failure_classes, sort_keys=True)}`. "
        f"Observed failure reasons: `{json.dumps(failure_reasons, sort_keys=True)}`. "
        f"Stage attribution: `{json.dumps(report.get('execution_summary', {}).get('failure_stage_counts', {}), sort_keys=True)}`. "
        "Runs marked INCOMPLETE must not be interpreted as a full four-way quality comparison. "
        "The failure report records exact stage and question ID in the per-question JSON/CSV data.",
        "",
        "## Comparison",
        "",
        "| Configuration | Retrieval N | Judge N | Operational N | Recall@K | Precision@K | MRR | nDCG@K | Faithfulness | Relevancy | Correctness | Cit. Precision | Cit. Coverage | Cit. Validity | True Abstention | False Abstention | Partial Abstention | Coverage | P95 Total ms | Tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        summary = run["summary"]
        lines.append(
            f"| {summary['configuration']} | {summary['retrieval_evaluated_cases']} | "
            f"{summary['judge_scored_cases']} | "
            f"{summary['operational']['planned_cases']} | "
            f"{metric(summary['recall_at_k'])} | "
            f"{metric(summary['precision_at_k'])} | {metric(summary['mrr'])} | "
            f"{metric(summary['ndcg_at_k'])} | {metric(summary['faithfulness'])} | "
            f"{metric(summary['answer_relevancy'])} | {metric(summary['correctness'])} | "
            f"{metric(summary['citation_precision'])} | {metric(summary['citation_coverage'])} | "
            f"{metric(summary['citation_validity'])} | "
            f"{metric(summary['true_abstention_rate'])} | {metric(summary['false_abstention_rate'])} | "
            f"{metric(summary['partial_abstention_rate'])} | "
            f"{metric(summary['answerable_question_coverage'])} | "
            f"{metric(summary['p95_total_latency_ms'], 1)} | "
            f"{metric(summary['total_tokens'], 0)} |"
        )
    lines.extend(["", "## Case execution", ""])
    for run in report["runs"]:
        summary = run["summary"]
        lines.append(
            f"- **{summary['configuration']}:** {summary['complete_cases']} complete, "
            f"{summary['partial_cases']} partial, {summary['unanswerable_cases']} unanswerable; "
            f"{summary['failed_cases']} failed case executions "
            f"({json.dumps(summary.get('failure_stage_counts', {}), sort_keys=True)} by stage), "
            f"{judge_failure_detail}; judge ceiling "
            f"{metric(summary['judge_ceiling_rate'])} across "
            f"{summary['judge_scored_cases']} successfully judged cases."
        )
        failed_ids = summary.get("failed_case_ids", [])
        if failed_ids:
            lines.append(f"  - Failed case IDs: {', '.join(failed_ids)}")
        judge_failed_ids = summary.get("judge_failed_case_ids", [])
        if judge_failed_ids:
            lines.append(f"  - Judge-only failure IDs: {', '.join(judge_failed_ids)}")
    failure_details = report.get("execution_summary", {}).get("failure_report", [])
    if failure_details:
        lines.extend(["", "## Detailed failure report", ""])
        lines.extend(
            f"- **{failure['configuration']} / {failure['question_id']} / "
            f"{failure['stage']}:** {failure.get('error') or 'No error detail'}"
            for failure in failure_details
        )
    pdf_fallbacks = [
        event
        for event in report.get("run_stages", [])
        if event.get("status") == "fallback"
        and str(event.get("stage", "")).startswith("pdf_")
    ]
    if pdf_fallbacks:
        lines.extend(["", "## PDF extraction fallbacks", ""])
        lines.extend(
            f"- **{event['stage']}:** "
            f"{event.get('error') or json.dumps(event.get('details', {}), sort_keys=True)}"
            for event in pdf_fallbacks
        )
    bootstrap = report.get("paired_bootstrap", {})
    if bootstrap.get("metrics"):
        lines.extend(
            [
                "",
                "## Paired bootstrap 95% confidence intervals",
                "",
                f"Seed: `{bootstrap['seed']}`; resamples: `{bootstrap['samples']}`. "
                "Differences are configuration minus the baseline configuration.",
                "",
                "| Metric | Paired cases | Configuration | Mean 95% CI | Difference vs baseline 95% CI |",
                "| --- | ---: | --- | --- | --- |",
            ]
        )
        for metric_name, result in bootstrap["metrics"].items():
            for configuration, interval in result.get("configurations", {}).items():
                lines.append(
                    f"| {metric_name} ({result.get('comparison_type', 'paired')}; "
                        f"planned n={result.get('planned_case_count', result['paired_case_count'])}) | "
                        f"{result['paired_case_count']} | {configuration} | "
                    f"{interval['mean_ci_95'][0]:.4f} to {interval['mean_ci_95'][1]:.4f} | "
                    f"{interval['paired_difference_vs_baseline_ci_95'][0]:.4f} to "
                    f"{interval['paired_difference_vs_baseline_ci_95'][1]:.4f} |"
                )
    lines.extend(["", "## Charts", ""])
    lines.extend(f"- [{name}](./{name})" for name in chart_names)
    lines.extend(["", "## System performance", ""])
    for run in report["runs"]:
        summary = run["summary"]
        lines.append(
            f"- **{summary['configuration']}:** retrieval mean/p95 "
            f"{metric(summary['mean_retrieval_latency_ms'], 1)}/"
            f"{metric(summary['p95_retrieval_latency_ms'], 1)} ms "
            f"(n={summary['retrieval_latency_sample_count']}); generation mean/p95 "
            f"{metric(summary['mean_generation_latency_ms'], 1)}/"
            f"{metric(summary['p95_generation_latency_ms'], 1)} ms "
            f"(n={summary['generation_latency_sample_count']}); "
            f"{summary['prompt_tokens']} prompt + {summary['output_tokens']} output tokens."
        )
        for stage, timing in summary["flashrank_timing"].items():
            lines.append(
                f"  - {stage}: mean {metric(timing['mean_ms'], 1)} ms, "
                f"P95 {metric(timing['p95_ms'], 1)} ms (n={timing['sample_count']})."
            )
    if unknown_stage_count:
        insertion_point = lines.index("## LLM-judge saturation analysis")
        lines[insertion_point:insertion_point] = [
            "**Stage/latency caveat:** historical records in this run lack precise stage attribution; inspect per-question traces before interpreting failure-related latency.",
            "",
        ]
    return "\n".join(lines) + "\n"


def build_report(
    *,
    dataset_path: Path,
    dataset_size: int,
    top_k: int,
    runs: list[dict[str, Any]],
    generation_model: str,
    judge_model: str,
    embedding_model: str,
    dataset_bytes: bytes,
    corpus_manifest: list[dict[str, Any]],
    python_version: str | None = None,
    generation_temperature: float | None = None,
    paired_bootstrap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    failed_cases = sum(
        run["summary"].get("operational", {}).get(
            "operational_failures", run["summary"].get("failed_cases", 0)
        )
        for run in runs
    )
    judge_failed_cases = sum(
        run["summary"].get("judge_failed_cases", 0) for run in runs
    )
    failure_classes: dict[str, int] = {}
    failure_reasons: dict[str, int] = {}
    failure_stage_counts: dict[str, int] = {}
    failure_report: list[dict[str, Any]] = []
    for run in runs:
        for case in run["cases"]:
            if not case.get("operational_success", case.get("status") == "ok"):
                error = str(case.get("error") or "UnknownError")
                error_class = error.split(":", 1)[0]
                failure_classes[error_class] = failure_classes.get(error_class, 0) + 1
                lowered_error = error.casefold()
                if "tokens per day" in lowered_error:
                    reason = "provider token-per-day limit"
                elif error_class == "ValidationError":
                    reason = "invalid structured judge response"
                else:
                    reason = error_class
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            for failure in case.get("failure_stages", []):
                stage = str(failure["stage"])
                failure_stage_counts[stage] = failure_stage_counts.get(stage, 0) + 1
                failure_report.append({
                    "configuration": case.get("configuration", run["configuration"]),
                    "question_id": case.get("case_id"),
                    "stage": stage,
                    "error": failure.get("error"),
                })
    return {
        "benchmark_status": (
            "incomplete" if failed_cases or judge_failed_cases else "complete"
        ),
        "execution_summary": {
            "configuration_count": len(runs),
            "attempted_case_runs": sum(
                run["summary"]["total_cases"] for run in runs
            ),
            "failed_case_executions": failed_cases,
            "judge_only_failures": judge_failed_cases,
            "operational_failures": failed_cases,
            "failure_classes": failure_classes,
            "failure_reasons": failure_reasons,
            "failure_stage_counts": failure_stage_counts,
            "failure_report": failure_report,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_size": dataset_size,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "top_k": top_k,
        "generation_model": generation_model,
        "judge_model": judge_model,
        "embedding_model": embedding_model,
        "generation_temperature": generation_temperature,
        "python_version": python_version or platform.python_version(),
        "corpus_manifest": corpus_manifest,
        "runs": runs,
        "paired_bootstrap": paired_bootstrap or {},
        "measured_results": [
            "per-question and aggregate metrics",
            "stage-attributed failure counts and question IDs",
            "retrieval/generation/total latency and P95",
            "prompt and output token counts",
            "FlashRank initialization, tokenization, ONNX inference, and rerank latency",
        ],
        "limitations": [
            "single small-PDF corpus with repeated evidence chunks",
            "LLM-judged answer metrics are not human annotations",
            "remote model outputs and network latency can vary",
        ],
    }