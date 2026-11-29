"""Integration tests for FastAPI endpoints using isolated temp ChromaDB and a fake generator."""

import gc
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.core.pdf_parser import ScientificPDFParser
from backend.core.rag_pipeline import ScientificRAGPipeline
from backend.core.retriever import HybridRetriever
from backend.main import create_app
from scripts.test_pdf_parser import build_sample_scientific_pdf
from tests.test_retriever import DeterministicBagEmbedder, KeywordOverlapReranker


class FakeGenerator:
    """Deterministic generator returning structured grounded JSON for FastAPI tests."""

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        response_mime_type: str | None = None,
        response_schema=None,
    ) -> dict:
        if "quantum teleportation" in prompt.lower():
            payload = {
                "answer": "The uploaded papers do not contain evidence on quantum teleportation.",
                "insufficient_evidence": True,
                "missing_information": "No sections mention quantum teleportation.",
                "cited_sources": [],
            }
        else:
            payload = {
                "answer": (
                    "RRF + FlashRank achieved a Faithfulness score of 0.95 +/- 0.01 "
                    "(p < 0.001) [Hybrid Neural Retrieval for Clinical Trial Synthesis, 3. Results, Page 2]."
                ),
                "insufficient_evidence": False,
                "missing_information": None,
                "cited_sources": [
                    "[Hybrid Neural Retrieval for Clinical Trial Synthesis, 3. Results, Page 2]"
                ],
            }
        return {
            "text": json.dumps(payload),
            "model": "fake-generator-test",
            "prompt_tokens": 120,
            "output_tokens": 42,
        }


class TestFastAPIBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.pdf_path = Path(self.tmp_dir.name) / "sample.pdf"
        build_sample_scientific_pdf(self.pdf_path)

        settings = Settings(
            GROQ_API_KEY="test-key",
            CHROMA_PERSIST_DIR=Path(self.tmp_dir.name) / "chroma",
            CHROMA_COLLECTION_NAME="api_test_collection",
        )
        retriever = HybridRetriever(
            settings=settings,
            persist_dir=Path(self.tmp_dir.name) / "chroma",
            collection_name="api_test_collection",
            embedder=DeterministicBagEmbedder(),
            reranker=KeywordOverlapReranker(),
        )
        self.retriever = retriever
        pipeline = ScientificRAGPipeline(
            retriever=retriever,
            generator=FakeGenerator(),
        )
        app = create_app(
            settings=settings,
            parser=ScientificPDFParser(chunk_size=900, chunk_overlap=150),
            retriever=retriever,
            rag_pipeline=pipeline,
        )
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.client.close()
        self.retriever.close()
        # TestClient retains the app (and its retriever); release Chroma's
        # remaining references before TemporaryDirectory removes SQLite files.
        self.client = None
        self.retriever = None
        gc.collect()
        self.tmp_dir.cleanup()

    def test_full_api_lifecycle(self) -> None:
        # 1. Health check on empty index
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["indexed_papers"], 0)

        # 2. Reject non-PDF upload
        bad_upload = self.client.post(
            "/papers/ingest",
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )
        self.assertEqual(bad_upload.status_code, 400)

        # 3. Preview extraction before paying for embeddings
        with self.pdf_path.open("rb") as fh:
            preview = self.client.post(
                "/papers/preview",
                files={"file": ("sample.pdf", fh, "application/pdf")},
            )
        self.assertEqual(preview.status_code, 200)
        preview_data = preview.json()
        self.assertGreater(preview_data["chunk_count"], 0)
        self.assertIn("sections_detected", preview_data)

        # 4. Confirm the reviewed extraction and index it
        ingest = self.client.post(
            "/papers/ingest/confirm",
            json={"preview_id": preview_data["preview_id"]},
        )
        self.assertEqual(ingest.status_code, 201, ingest.text)
        ingest_data = ingest.json()
        self.assertGreater(ingest_data["chunks_indexed"], 0)
        paper_id = ingest_data["paper_id"]

        # 5. List papers
        papers_res = self.client.get("/papers")
        self.assertEqual(papers_res.status_code, 200)
        self.assertEqual(papers_res.json()["total_papers"], 1)

        # 6. Grounded RAG query
        q_res = self.client.post(
            "/query",
            json={"query": "What is the Faithfulness score for RRF + FlashRank?", "top_k": 3},
        )
        self.assertEqual(q_res.status_code, 200)
        q_data = q_res.json()
        self.assertFalse(q_data["insufficient_evidence"])
        self.assertIn("0.95 +/- 0.01", q_data["answer"])
        self.assertGreaterEqual(len(q_data["sources"]), 1)

        # 7. Out-of-scope query flags insufficient evidence
        oos_res = self.client.post(
            "/query",
            json={"query": "Explain the quantum teleportation protocol used.", "top_k": 3},
        )
        self.assertEqual(oos_res.status_code, 200)
        self.assertTrue(oos_res.json()["insufficient_evidence"])

        # 8. Delete paper
        del_res = self.client.delete(f"/papers/{paper_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(self.client.get("/papers").json()["total_papers"], 0)


if __name__ == "__main__":
    unittest.main()
