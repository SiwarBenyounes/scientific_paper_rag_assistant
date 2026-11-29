"""Deterministic unit tests for RAGEvaluator metrics and report rendering (Step 5)."""

import json
from pathlib import Path
import tempfile
import unittest

from backend.config import Settings
from backend.core.pdf_parser import ScientificPDFParser
from backend.core.rag_pipeline import ScientificRAGPipeline
from backend.core.retriever import HybridRetriever
from evaluation.evaluator import (
    RAGEvaluator,
    compute_average_precision,
    compute_faithfulness_score,
    render_markdown_report,
)
from scripts.test_pdf_parser import build_sample_scientific_pdf
from tests.test_api import FakeGenerator
from tests.test_retriever import DeterministicBagEmbedder, KeywordOverlapReranker


class FakeJudgeGenerator:
    """Deterministic LLM-as-a-judge stand-in for testing evaluation scoring math."""

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        response_mime_type: str | None = None,
        response_schema=None,
    ) -> dict:
        if "atomic factual claims" in prompt.lower():
            payload = {
                "claims": ["Claim 1", "Claim 2"],
                "supported_flags": [True, True],
                "rationale": "All claims appear in context.",
            }
        elif "reference ground truth" in prompt.lower() and "chunk_relevances" in prompt.lower():
            payload = {
                "chunk_relevances": [True, False, True],
                "rationale": "Ranks 1 and 3 are relevant.",
            }
        else:
            payload = {
                "score": 0.92,
                "rationale": "Directly answers the question.",
            }
        return {"text": json.dumps(payload), "model": "fake-judge"}


class TestRAGEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.retriever: HybridRetriever | None = None

    def tearDown(self) -> None:
        if self.retriever is not None:
            self.retriever.close()
            self.retriever = None
        self.tmp_dir.cleanup()

    def test_metric_math(self) -> None:
        # Rank 1 relevant (1/1), Rank 2 irrelevant, Rank 3 relevant (2/3) -> (1 + 0.6667)/2 = 0.8333
        self.assertAlmostEqual(
            compute_average_precision([True, False, True]), 0.8333, places=4
        )
        self.assertEqual(compute_average_precision([False, False]), 0.0)
        self.assertAlmostEqual(
            compute_faithfulness_score([True, True, False]), 0.6667, places=4
        )

    def test_end_to_end_evaluation_pipeline_offline(self) -> None:
        pdf_path = Path(self.tmp_dir.name) / "sample.pdf"
        build_sample_scientific_pdf(pdf_path)

        settings = Settings(GROQ_API_KEY="test-key")
        parser = ScientificPDFParser(chunk_size=900, chunk_overlap=150)
        parsed = parser.parse_pdf(pdf_path)

        self.retriever = HybridRetriever(
            settings=settings,
            persist_dir=Path(self.tmp_dir.name) / "chroma",
            collection_name="eval_unit_test",
            embedder=DeterministicBagEmbedder(),
            reranker=KeywordOverlapReranker(),
        )
        self.retriever.index_chunks(parsed.chunks)

        pipeline = ScientificRAGPipeline(
            retriever=self.retriever,
            generator=FakeGenerator(),
        )
        evaluator = RAGEvaluator(
            rag_pipeline=pipeline,
            judge_generator=FakeJudgeGenerator(),
        )

        mini_dataset = [
            {
                "id": "q1",
                "category": "table_lookup",
                "question": "What is the Faithfulness score for RRF + FlashRank?",
                "ground_truth": "0.95 +/- 0.01",
                "expected_insufficient_evidence": False,
            },
            {
                "id": "q2",
                "category": "abstention",
                "question": "Explain the quantum teleportation protocol.",
                "ground_truth": "Not in paper.",
                "expected_insufficient_evidence": True,
            },
        ]

        run_output = evaluator.evaluate_dataset(mini_dataset, top_k=3)
        summary = run_output["summary"]
        self.assertEqual(summary["total_cases"], 2)
        self.assertEqual(summary["faithfulness"], 1.0)
        self.assertEqual(summary["answer_relevance"], 0.92)
        self.assertAlmostEqual(summary["context_precision"], 0.8333, places=4)
        self.assertEqual(summary["abstention_accuracy"], 1.0)
        self.assertEqual(summary["citation_compliance_rate"], 1.0)

        md = render_markdown_report(
            {
                "generated_at_utc": "2026-11-18T00:00:00Z",
                "dataset_size": 2,
                "generation_model": "fake",
                "eval_model": "fake-judge",
                "runs": [run_output],
            }
        )
        self.assertIn("Aggregate Metrics", md)
        self.assertIn("0.833", md)


if __name__ == "__main__":
    unittest.main()
