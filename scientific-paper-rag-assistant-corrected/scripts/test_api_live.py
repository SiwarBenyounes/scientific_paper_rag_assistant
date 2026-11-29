"""Step 4 Live Verification Script: Exercise running FastAPI server end-to-end.

Start the server first in Terminal 1:
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

Then run this script in Terminal 2:
    python scripts/test_api_live.py
"""

from pathlib import Path
import sys

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import get_settings
from scripts.test_pdf_parser import build_sample_scientific_pdf


def main() -> int:
    base_url = get_settings().api_base_url.rstrip("/")
    sample_pdf = PROJECT_ROOT / "data" / "raw_pdfs" / "sample_paper.pdf"
    if not sample_pdf.exists():
        build_sample_scientific_pdf(sample_pdf)

    with httpx.Client(base_url=base_url, timeout=90.0) as client:
        # 1. Health check
        print(f"[1/4] Checking GET {base_url}/health ...")
        health = client.get("/health")
        health.raise_for_status()
        print(f"      Health: {health.json()}")

        # 2. Ingest PDF
        print(f"[2/4] Ingesting {sample_pdf.name} via POST /papers/ingest ...")
        with sample_pdf.open("rb") as fh:
            ingest = client.post(
                "/papers/ingest",
                files={"file": (sample_pdf.name, fh, "application/pdf")},
            )
        ingest.raise_for_status()
        ingest_json = ingest.json()
        print(
            f"      Ingested '{ingest_json['paper_title']}' "
            f"(chunks={ingest_json['chunks_indexed']}, latency={ingest_json['ingestion_latency_ms']} ms)"
        )

        # 3. Grounded Query (Answerable)
        print("[3/4] Querying answerable question via POST /query ...")
        q1 = client.post(
            "/query",
            json={
                "query": "What statistical test was used and what Faithfulness and p-value did RRF + FlashRank achieve?",
                "top_k": 4,
                "use_reranker": True,
            },
        )
        q1.raise_for_status()
        q1_json = q1.json()
        print(f"      Answer:\n        {q1_json['answer']}")
        print(f"      Insufficient evidence: {q1_json['insufficient_evidence']}")
        print(
            f"      Latencies -> retrieval: {q1_json['retrieval_latency_ms']} ms, "
            f"generation: {q1_json['generation_latency_ms']} ms"
        )

        # 4. Out-of-scope Query (Tests anti-hallucination guardrail)
        print("[4/4] Querying out-of-scope question via POST /query ...")
        q2 = client.post(
            "/query",
            json={
                "query": "What dose of metformin was administered in the mouse diabetes cohort?",
                "top_k": 3,
                "use_reranker": True,
            },
        )
        q2.raise_for_status()
        q2_json = q2.json()
        print(f"      Answer:\n        {q2_json['answer']}")
        print(f"      Insufficient evidence: {q2_json['insufficient_evidence']}")
        print(f"      Missing info: {q2_json['missing_information']}")

    print("\n[SUCCESS] Step 4 FastAPI backend live verification passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
