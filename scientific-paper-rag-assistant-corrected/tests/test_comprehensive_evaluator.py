"""Focused tests for comprehensive evaluation metric definitions."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.core.rag_pipeline import ScientificRAGPipeline
from backend.core.retriever import RetrievedChunk, _FlashRankAdapter
from backend.core.stage_instrumentation import timed_stage
from evaluation.comprehensive import (
    ComprehensiveRAGEvaluator,
    _citation_metrics,
    _percentile,
    _retrieval_metrics,
    paired_bootstrap_comparison,
    render_comprehensive_report,
)
from evaluation.stage_trace import StageTrace


class _FailingPipeline:
    def answer_question(self, *args, **kwargs):
        raise RuntimeError("test provider failure")


class _CompletedPipeline:
    def answer_question(self, *args, **kwargs):
        return {
            "answer": "Verified answer.",
            "sources": [
                {
                    "chunk_id": "result-1",
                    "section": "Results",
                    "citation_tag": "[Paper, Results, Page 1]",
                }
            ],
            "insufficient_evidence": False,
            "retrieval_latency_ms": 2.0,
            "generation_latency_ms": 7.0,
            "total_latency_ms": 9.0,
            "prompt_tokens": 12,
            "output_tokens": 4,
        }


class _FailingJudge:
    def generate_text(self, *args, **kwargs):
        raise RuntimeError("judge token limit")


class _FailingGenerator:
    def generate_text(self, *args, **kwargs):
        raise RuntimeError("generation provider rate limit")


class _InvalidJsonGenerator:
    def generate_text(self, *args, **kwargs):
        return {"text": "{invalid"}


class _ValidJudge:
    def generate_text(self, *args, **kwargs):
        return {
            "text": json.dumps(
                {
                    "faithfulness": 0.9,
                    "answer_relevancy": 0.8,
                    "correctness": 0.7,
                    "rationale": "Mocked offline judgment.",
                }
            )
        }


class _MalformedJudge:
    def generate_text(self, *args, **kwargs):
        return {"text": "{invalid"}


class _TraceableRetriever:
    def retrieve(self, query, *, stage_recorder=None, **kwargs):
        return [
            RetrievedChunk(
                chunk_id="result-1",
                content="Verified answer from results.",
                paper_id="paper-1",
                paper_title="Paper",
                source_filename="paper.pdf",
                section="Results",
                page_number=1,
                page_end=1,
                chunk_type="text",
                dense_rank=1,
                dense_score=0.9,
                bm25_rank=1,
                bm25_score=0.9,
                rrf_score=0.03,
                rerank_score=None,
                final_score=0.03,
            )
        ]


class _FakeTensor:
    def __init__(self, rows):
        self.shape = (rows, 3)


class _FakeTokenizer:
    def encode_batch(self, pairs):
        return pairs


class _FakeONNXSession:
    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, output_names, input_feed, *args, **kwargs):
        return [[0.8] * input_feed["input_ids"].shape[0]]


class _FakeRanker:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.session = _FakeONNXSession()

    def rerank(self, request):
        self.tokenizer.encode_batch(
            [[request.query, passage["text"]] for passage in request.passages]
        )
        self.session.run(
            None,
            {"input_ids": _FakeTensor(len(request.passages))},
        )
        return [
            {"id": passage["id"], "score": 0.8}
            for passage in request.passages
        ]


class TestComprehensiveEvaluationMetrics(unittest.TestCase):
    def test_report_lists_pdf_fallbacks_without_treating_them_as_failures(self) -> None:
        markdown = render_comprehensive_report(
            {
                "runs": [],
                "generated_at_utc": "test",
                "dataset_path": "test.json",
                "dataset_size": 0,
                "top_k": 1,
                "dataset_sha256": "test",
                "corpus_manifest": [],
                "execution_summary": {},
                "run_stages": [
                    {
                        "stage": "pdf_layout_conversion",
                        "status": "fallback",
                        "error": "layout unavailable",
                    },
                    {
                        "stage": "pdf_native_text_extraction",
                        "status": "completed",
                    },
                ],
            },
            [],
        )

        self.assertIn("## PDF extraction fallbacks", markdown)
        self.assertIn("**pdf_layout_conversion:** layout unavailable", markdown)
        self.assertNotIn("pdf_native_text_extraction", markdown)

    def test_retrieval_metrics_use_ranked_gold_chunks(self) -> None:
        results = [
            {"chunk_id": "wrong"},
            {"chunk_id": "gold-2"},
            {"chunk_id": "gold-1"},
        ]
        metrics = _retrieval_metrics(results, {"gold-1", "gold-2"}, 3)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertAlmostEqual(metrics["precision_at_k"], 0.6667, places=4)
        self.assertAlmostEqual(metrics["mrr"], 0.5, places=4)
        self.assertAlmostEqual(metrics["ndcg_at_k"], 0.6934, places=4)

    def test_citation_coverage_ignores_periods_in_section_labels(self) -> None:
        tag = "[Paper, 1. Introduction, Page 1]"
        metrics = _citation_metrics(
            f"The result is supported {tag}.",
            [{"citation_tag": tag, "section": "1. Introduction"}],
            "1. Introduction",
        )
        self.assertEqual(metrics["citation_precision"], 1.0)
        self.assertEqual(metrics["citation_coverage"], 1.0)
        self.assertEqual(metrics["citation_validity"], 1.0)

    def test_citation_precision_accepts_multiple_expected_sections(self) -> None:
        intro = "[Paper, 1. Introduction, Page 1]"
        results = "[Paper, 3. Results, Page 2]"
        metrics = _citation_metrics(
            f"Claim one {intro}. Claim two {results}.",
            [
                {"citation_tag": intro, "section": "1. Introduction"},
                {"citation_tag": results, "section": "3. Results"},
            ],
            ["1. Introduction", "3. Results"],
        )
        self.assertEqual(metrics["citation_precision"], 1.0)
        self.assertEqual(metrics["citation_validity"], 1.0)

    def test_malformed_citation_is_invalid_but_still_present(self) -> None:
        metrics = _citation_metrics("Claim [not a valid citation].", [], "Results")
        self.assertEqual(metrics["citation_precision"], 0.0)
        self.assertEqual(metrics["citation_validity"], 0.0)
        self.assertEqual(metrics["citation_coverage"], 1.0)

    def test_percentile_is_interpolated_and_empty_is_unavailable(self) -> None:
        self.assertIsNone(_percentile([], 0.95))
        self.assertEqual(_percentile([10.0, 20.0, 30.0, 40.0], 0.95), 38.5)

    def test_failed_cases_are_retained_and_score_as_failures(self) -> None:
        evaluator = ComprehensiveRAGEvaluator(
            rag_pipeline=_FailingPipeline(),
            judge_generator=None,
        )
        result = evaluator.evaluate_dataset(
            [
                {
                    "id": "q-fails",
                    "question": "Question?",
                    "ground_truth": "Verified answer.",
                    "expected_section": "Results",
                }
            ],
            top_k=4,
            retrieval_mode="dense",
            use_reranker=False,
            configuration="Dense",
        )
        self.assertEqual(result["summary"]["total_cases"], 1)
        self.assertEqual(result["summary"]["failed_cases"], 1)
        self.assertEqual(result["summary"]["failed_case_ids"], ["q-fails"])
        self.assertIsNone(result["cases"][0]["recall_at_k"])
        self.assertIsNone(result["cases"][0]["correctness"])
        self.assertIn("test provider failure", result["cases"][0]["error"])

    def test_unanswerable_and_partial_cases_have_separate_denominators(self) -> None:
        evaluator = ComprehensiveRAGEvaluator(
            rag_pipeline=_FailingPipeline(),
            judge_generator=None,
        )
        result = evaluator.evaluate_dataset(
            [
                {
                    "id": "complete",
                    "question": "Q?",
                    "ground_truth": "A.",
                    "evidence_status": "complete",
                    "expected_section": "Results",
                    "relevant_chunk_ids": ["result-1"],
                },
                {
                    "id": "partial",
                    "question": "Q?",
                    "ground_truth": "Partly supported A.",
                    "evidence_status": "partial",
                    "expected_section": "Results",
                    "relevant_chunk_ids": ["result-1"],
                },
                {
                    "id": "unanswerable",
                    "question": "Q?",
                    "ground_truth": "Not in corpus.",
                    "evidence_status": "unanswerable",
                    "expected_sections": [],
                    "relevant_chunk_ids": [],
                },
            ],
            top_k=4,
            retrieval_mode="dense",
            use_reranker=False,
            configuration="Dense",
        )
        summary = result["summary"]
        self.assertEqual(summary["complete_cases"], 1)
        self.assertEqual(summary["partial_cases"], 1)
        self.assertEqual(summary["unanswerable_cases"], 1)
        self.assertEqual(summary["retrieval_labeled_cases"], 2)
        self.assertEqual(result["cases"][2]["recall_at_k"], None)
        self.assertEqual(result["cases"][2]["retrieval_labeled"], False)

    def test_judge_failure_preserves_rag_and_latency_measurements(self) -> None:
        evaluator = ComprehensiveRAGEvaluator(
            rag_pipeline=_CompletedPipeline(),
            judge_generator=_FailingJudge(),
        )
        result = evaluator.evaluate_dataset(
            [
                {
                    "id": "judge-fails",
                    "question": "Question?",
                    "ground_truth": "Verified answer.",
                    "evidence_status": "complete",
                    "expected_section": "Results",
                    "relevant_chunk_ids": ["result-1"],
                }
            ],
            top_k=1,
            retrieval_mode="dense",
            use_reranker=False,
            configuration="Dense",
        )
        case = result["cases"][0]
        self.assertEqual(case["status"], "judge_failed")
        self.assertEqual(case["recall_at_k"], 1.0)
        self.assertEqual(case["total_latency_ms"], 9.0)
        self.assertIsNone(case["correctness"])
        self.assertIn("judge token limit", case["judge_error"])
        self.assertEqual(result["summary"]["failed_cases"], 0)
        self.assertEqual(result["summary"]["judge_failed_cases"], 1)
        self.assertTrue(case["retrieval_success"])
        self.assertFalse(case["operational_success"])

    def test_completed_retrieval_survives_generation_failure(self) -> None:
        evaluator = ComprehensiveRAGEvaluator(
            rag_pipeline=ScientificRAGPipeline(
                retriever=_TraceableRetriever(),
                generator=_FailingGenerator(),
            ),
            judge_generator=_FailingJudge(),
        )
        result = evaluator.evaluate_dataset(
            [
                {
                    "id": "generation-fails",
                    "question": "What happened?",
                    "ground_truth": "Verified answer.",
                    "evidence_status": "complete",
                    "expected_section": "Results",
                    "relevant_chunk_ids": ["result-1"],
                }
            ],
            top_k=1,
            retrieval_mode="dense",
            use_reranker=False,
            configuration="Dense",
        )
        case = result["cases"][0]
        self.assertEqual(case["status"], "failed")
        self.assertEqual(case["failure_stage"], "groq_generation")
        self.assertTrue(case["retrieval_success"])
        self.assertEqual(case["retrieved_chunk_ids"], ["result-1"])
        self.assertEqual(case["recall_at_k"], 1.0)
        self.assertIsNotNone(case["retrieval_latency_ms"])
        self.assertIsNotNone(case["total_latency_ms"])
        retrieval_stage = next(
            stage for stage in case["stages"] if stage["stage"] == "retrieval"
        )
        self.assertIn("retrieval_latency_ms", retrieval_stage["details"])
        self.assertEqual(
            retrieval_stage["details"]["retrieved_chunk_ids"],
            ["result-1"],
        )
        self.assertIsNone(case["correctness"])
        self.assertFalse(case["operational_success"])

    def test_json_validation_failure_is_attributed_without_changing_fallback(self) -> None:
        evaluator = ComprehensiveRAGEvaluator(
            rag_pipeline=ScientificRAGPipeline(
                retriever=_TraceableRetriever(),
                generator=_InvalidJsonGenerator(),
            ),
            judge_generator=_ValidJudge(),
        )
        result = evaluator.evaluate_case(
            {
                "id": "invalid-json",
                "question": "What happened?",
                "ground_truth": "Verified answer.",
                "evidence_status": "complete",
                "expected_section": "Results",
                "relevant_chunk_ids": ["result-1"],
            },
            top_k=1,
            retrieval_mode="dense",
            use_reranker=False,
            configuration="Dense",
        )
        self.assertEqual(result["failure_stage"], "json_validation")
        self.assertEqual(result["status"], "partial_failure")
        self.assertIn("invalid", result["answer"])
        self.assertEqual(result["correctness"], 0.7)
        self.assertFalse(result["operational_success"])

    def test_judge_json_validation_failure_is_attributed(self) -> None:
        evaluator = ComprehensiveRAGEvaluator(
            rag_pipeline=_CompletedPipeline(),
            judge_generator=_MalformedJudge(),
        )
        result = evaluator.evaluate_case(
            {
                "id": "invalid-judge-json",
                "question": "Question?",
                "ground_truth": "Verified answer.",
                "evidence_status": "complete",
                "expected_section": "Results",
                "relevant_chunk_ids": ["result-1"],
            },
            top_k=1,
            retrieval_mode="dense",
            use_reranker=False,
            configuration="Dense",
        )
        self.assertEqual(result["failure_stage"], "judge_json_validation")
        self.assertIsNone(result["correctness"])
        self.assertFalse(result["operational_success"])

    def test_quality_bootstrap_excludes_missing_scores_but_operations_include_all(self) -> None:
        runs = [
            {
                "configuration": "Dense",
                "cases": [
                    {"case_id": "a", "correctness": 1.0, "operational_success": True},
                    {"case_id": "b", "correctness": None, "operational_success": False},
                ],
            },
            {
                "configuration": "BM25",
                "cases": [
                    {"case_id": "a", "correctness": 0.5, "operational_success": True},
                ],
            },
        ]
        result = paired_bootstrap_comparison(
            runs,
            metrics=["correctness", "operational_success"],
            samples=100,
            seed=11,
        )["metrics"]
        self.assertEqual(result["correctness"]["paired_case_count"], 1)
        self.assertEqual(result["correctness"]["planned_case_count"], 2)
        self.assertEqual(result["operational_success"]["paired_case_count"], 2)
        self.assertEqual(
            result["operational_success"]["available_scores_per_configuration"],
            {"Dense": 2, "BM25": 2},
        )

    def test_operational_summary_uses_every_planned_case(self) -> None:
        evaluator = ComprehensiveRAGEvaluator(
            rag_pipeline=_FailingPipeline(),
            judge_generator=None,
        )
        result = evaluator.evaluate_dataset(
            [
                {"id": "first", "question": "Q1?", "ground_truth": "A1."},
                {"id": "second", "question": "Q2?", "ground_truth": "A2."},
            ],
            top_k=1,
            retrieval_mode="dense",
            use_reranker=False,
            configuration="Dense",
        )
        operational = result["summary"]["operational"]
        self.assertEqual(operational["planned_cases"], 2)
        self.assertEqual(operational["operational_successes"], 0)
        self.assertEqual(operational["operational_success_rate"], 0.0)

    def test_flashrank_stage_timing_uses_mocked_ranker_only(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            trace = StageTrace()
            adapter = _FlashRankAdapter(
                "mock-model",
                Path(temporary_directory),
                ranker_factory=lambda **kwargs: _FakeRanker(),
            )
            result = adapter.rerank_timed(
                "query",
                [{"id": "chunk-1", "text": "passage"}],
                stage_recorder=trace,
            )
        self.assertEqual(result[0]["id"], "chunk-1")
        events = {event["stage"]: event for event in trace.events}
        self.assertTrue({
            "reranker_initialization",
            "flashrank_tokenization",
            "flashrank_onnx_inference",
            "flashrank_rerank_total",
        }.issubset(events))
        self.assertEqual(
            events["flashrank_onnx_inference"]["details"]["execution_providers"],
            ["CPUExecutionProvider"],
        )
        self.assertEqual(
            events["flashrank_rerank_total"]["details"]["candidate_count"],
            1,
        )

    def test_timed_stage_records_details_updated_within_context(self) -> None:
        trace = StageTrace()
        with timed_stage(trace, "retrieval", details={"limit": 4}) as details:
            details["candidate_count"] = 2
        self.assertEqual(
            trace.events[0]["details"],
            {"limit": 4, "candidate_count": 2},
        )

    def test_paired_bootstrap_is_reproducible_and_case_paired(self) -> None:
        runs = [
            {
                "configuration": "Dense",
                "cases": [
                    {"case_id": "a", "recall_at_k": 0.0},
                    {"case_id": "b", "recall_at_k": 1.0},
                ],
            },
            {
                "configuration": "BM25",
                "cases": [
                    {"case_id": "a", "recall_at_k": 1.0},
                    {"case_id": "b", "recall_at_k": 1.0},
                ],
            },
        ]
        first = paired_bootstrap_comparison(
            runs, metrics=["recall_at_k"], samples=100, seed=7
        )
        second = paired_bootstrap_comparison(
            runs, metrics=["recall_at_k"], samples=100, seed=7
        )
        self.assertEqual(first, second)
        result = first["metrics"]["recall_at_k"]
        self.assertEqual(result["paired_case_count"], 2)
        self.assertEqual(
            result["configurations"]["BM25"]["paired_difference_vs_baseline_ci_95"],
            [0.0, 1.0],
        )


if __name__ == "__main__":
    unittest.main()
