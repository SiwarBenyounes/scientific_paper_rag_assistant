"""Verify local MiniLM embeddings, hybrid retrieval, and FlashRank reranking."""

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import get_settings
from backend.core.local_embedder import SentenceTransformerEmbedder
from backend.core.pdf_parser import ScientificPDFParser
from backend.core.retriever import HybridRetriever
from scripts.test_pdf_parser import build_sample_scientific_pdf


def main() -> int:
    settings = get_settings()
    if len(sys.argv) > 1:
        pdf_path = Path(sys.argv[1])
    else:
        pdf_path = PROJECT_ROOT / "data" / "raw_pdfs" / "sample_paper.pdf"
        if not pdf_path.exists():
            build_sample_scientific_pdf(pdf_path)

    print(f"[1/3] Parsing PDF: {pdf_path}")
    parser = ScientificPDFParser(chunk_size=900, chunk_overlap=150)
    parsed = parser.parse_pdf(pdf_path)
    print(f"      Extracted {len(parsed.chunks)} chunks across {len(parsed.sections_detected)} sections.")

    print("[2/3] Indexing into ChromaDB (local MiniLM embeddings) + BM25...")
    t0 = time.perf_counter()
    retriever = HybridRetriever(
        settings=settings,
        persist_dir=PROJECT_ROOT / "data" / "chroma_db",
        collection_name="step3_smoke_test_minilm_l6_v2",
        embedder=SentenceTransformerEmbedder(settings=settings),
    )
    indexed_count = retriever.index_chunks(parsed.chunks)
    print(f"      Indexed {indexed_count} chunks in {time.perf_counter() - t0:.2f}s.")

    test_queries = [
        "What statistical test and significance threshold were used?",
        "What is the exact Faithfulness and p-value for RRF + FlashRank?",
        "BNT162b2 HR = 0.68",
    ]

    print("[3/3] Running Hybrid Search (Dense + BM25 + RRF + FlashRank Reranker)...")
    for query in test_queries:
        print("\n" + "=" * 76)
        print(f"QUERY: {query}")
        q_start = time.perf_counter()
        results = retriever.retrieve(query, top_k=3, use_reranker=True)
        elapsed_ms = (time.perf_counter() - q_start) * 1000

        if not results:
            print("[FAIL] No results returned.")
            return 1

        print(f"Retrieved {len(results)} chunks in {elapsed_ms:.1f} ms:")
        for rank, hit in enumerate(results, start=1):
            rerank_str = f"{hit.rerank_score:.4f}" if hit.rerank_score is not None else "N/A"
            print(
                f"  #{rank} {hit.citation_tag()} | type={hit.chunk_type}\n"
                f"     dense_rank={hit.dense_rank} ({hit.dense_score}) | "
                f"bm25_rank={hit.bm25_rank} ({hit.bm25_score}) | "
                f"rrf={hit.rrf_score} | rerank={rerank_str}"
            )
            snippet = hit.content.replace("\n", " ")[:180]
            print(f"     preview: {snippet}...")

    print("\n[SUCCESS] Step 3 Hybrid Retrieval (ChromaDB + BM25 + RRF + FlashRank) verified!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
