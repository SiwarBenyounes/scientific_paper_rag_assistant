"""Deterministic unit tests for HybridRetriever (Step 3, zero API calls)."""

import hashlib
import math
import gc
from pathlib import Path
import tempfile
import unittest

from backend.core.pdf_parser import DocumentChunk
from backend.core.retriever import HybridRetriever, tokenize_scientific
from evaluation.stage_trace import StageTrace


class DeterministicBagEmbedder:
    """Fast local bag-of-characters/words embedder for offline unit tests."""

    DIM = 64

    def __init__(self) -> None:
        self.document_calls = 0

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for tok in tokenize_scientific(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            bucket = digest[0] % self.DIM
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class KeywordOverlapReranker:
    """Deterministic cross-encoder stand-in for offline unit testing."""

    def rerank(self, query: str, passages: list[dict]) -> list[dict]:
        q_tokens = set(tokenize_scientific(query))
        scored = []
        for p in passages:
            p_tokens = set(tokenize_scientific(p["text"]))
            overlap = len(q_tokens & p_tokens) / max(1, len(q_tokens))
            scored.append({"id": p["id"], "score": float(overlap)})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored


def _make_chunk(
    cid: str,
    paper_id: str,
    title: str,
    section: str,
    page: int,
    content: str,
    chunk_type: str = "text",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        paper_id=paper_id,
        paper_title=title,
        source_filename=f"{paper_id}.pdf",
        section=section,
        page_number=page,
        page_end=page,
        chunk_type=chunk_type,
        chunk_index=0,
        content=content,
        char_count=len(content),
        metadata={
            "paper_id": paper_id,
            "paper_title": title,
            "source_filename": f"{paper_id}.pdf",
            "section": section,
            "page_number": page,
            "page_end": page,
            "chunk_type": chunk_type,
            "chunk_index": 0,
        },
    )


class TestHybridRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.reopened: HybridRetriever | None = None
        self.retriever = HybridRetriever(
            persist_dir=Path(self.tmp_dir.name) / "chroma",
            collection_name="test_collection",
            embedder=DeterministicBagEmbedder(),
            reranker=KeywordOverlapReranker(),
        )
        self.chunks = [
            _make_chunk(
                "p1_text_0000",
                "paper1",
                "Vaccine Efficacy Study",
                "1. Introduction",
                1,
                "BNT162b2 demonstrated hazard ratio HR = 0.68 across SARS-CoV-2 cohorts.",
            ),
            _make_chunk(
                "p1_table_0001",
                "paper1",
                "Vaccine Efficacy Study",
                "3. Results",
                2,
                "| Method | Faithfulness | p-value |\n| RRF + FlashRank | 0.95 | < 0.001 |",
                chunk_type="table",
            ),
            _make_chunk(
                "p2_text_0000",
                "paper2",
                "Transformer Scaling Laws",
                "2. Methodology",
                3,
                "We trained autoregressive language models with cosine learning rate decay.",
            ),
        ]
        self.retriever.index_chunks(self.chunks)

    def tearDown(self) -> None:
        if self.reopened is not None:
            self.reopened.close()
            self.reopened = None
        self.retriever.close()
        self.retriever = None
        gc.collect()
        self.tmp_dir.cleanup()

    def test_scientific_tokenization_preserves_compounds_and_decimals(self) -> None:
        toks = tokenize_scientific("SARS-CoV-2 BNT162b2 p < 0.001")
        self.assertIn("sars-cov-2", toks)
        self.assertIn("sars", toks)
        self.assertIn("bnt162b2", toks)
        self.assertIn("0.001", toks)

    def test_hybrid_search_and_reranking(self) -> None:
        results = self.retriever.retrieve("BNT162b2 SARS-CoV-2 hazard ratio", top_k=2)
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "p1_text_0000")
        self.assertIsNotNone(results[0].bm25_rank)
        self.assertIsNotNone(results[0].dense_rank)
        self.assertIsNotNone(results[0].rerank_score)
        self.assertGreater(results[0].rrf_score, 0.0)

    def test_explicit_retrieval_modes_do_not_mix_candidates(self) -> None:
        dense_results = self.retriever.retrieve(
            "BNT162b2 hazard ratio", top_k=3, retrieval_mode="dense"
        )
        bm25_results = self.retriever.retrieve(
            "BNT162b2 hazard ratio", top_k=3, retrieval_mode="bm25"
        )
        self.assertTrue(dense_results)
        self.assertTrue(bm25_results)
        self.assertTrue(all(result.dense_rank is not None for result in dense_results))
        self.assertTrue(all(result.bm25_rank is not None for result in bm25_results))

    def test_stage_trace_records_retrieval_counts(self) -> None:
        trace = StageTrace()
        self.retriever.retrieve(
            "BNT162b2 hazard ratio",
            top_k=2,
            retrieval_mode="hybrid",
            use_reranker=False,
            stage_recorder=trace,
        )
        events = {event["stage"]: event for event in trace.events}
        self.assertGreater(events["dense_retrieval"]["details"]["candidate_count"], 0)
        self.assertGreater(events["bm25_retrieval"]["details"]["candidate_count"], 0)
        self.assertGreater(events["rrf_fusion"]["details"]["fused_candidate_count"], 0)
        self.assertGreater(
            events["retrieval_candidates"]["details"]["candidate_count"],
            0,
        )

    def test_reindexing_unchanged_chunks_skips_embedding(self) -> None:
        calls_before = self.retriever.embedder.document_calls
        indexed = self.retriever.index_chunks(self.chunks)
        self.assertEqual(indexed, len(self.chunks))
        self.assertEqual(self.retriever.embedder.document_calls, calls_before)

    def test_paper_filtering_and_bm25_persistence_on_restart(self) -> None:
        # Filter exclusively to paper2
        p2_only = self.retriever.retrieve("BNT162b2 cosine learning rate", paper_ids=["paper2"], top_k=3)
        self.assertTrue(all(r.paper_id == "paper2" for r in p2_only))

        # Re-open HybridRetriever from disk and ensure BM25 rebuilds from ChromaDB
        self.reopened = HybridRetriever(
            persist_dir=Path(self.tmp_dir.name) / "chroma",
            collection_name="test_collection",
            embedder=DeterministicBagEmbedder(),
            reranker=KeywordOverlapReranker(),
        )
        self.assertEqual(len(self.reopened.list_papers()), 2)
        hits = self.reopened.retrieve("FlashRank 0.001", top_k=2)
        self.assertEqual(hits[0].chunk_id, "p1_table_0001")

    def test_delete_paper_updates_chroma_and_bm25(self) -> None:
        deleted = self.retriever.delete_paper("paper1")
        self.assertEqual(deleted, 2)
        papers = self.retriever.list_papers()
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["paper_id"], "paper2")


if __name__ == "__main__":
    unittest.main()
