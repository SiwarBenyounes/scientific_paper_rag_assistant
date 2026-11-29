"""Smoke test Groq generation and local MiniLM embeddings."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import get_settings
from backend.core.groq_client import GroqGenerator
from backend.core.local_embedder import SentenceTransformerEmbedder


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    try:
        settings.validate_api_key()
        print(f"[1/2] Testing Groq model: {settings.groq_generation_model}")
        result = GroqGenerator(settings=settings).generate_text(
            "In one concise sentence, define Reciprocal Rank Fusion in information retrieval."
        )
        if not result["text"].strip():
            print("[FAIL] Groq returned an empty response.")
            return 1
        print(f"[OK] Generation response: {result['text'].strip()}")

        print(f"\n[2/2] Testing local embeddings: {settings.local_embedding_model}")
        vector = SentenceTransformerEmbedder(settings=settings).embed_query(
            "Statistical power analysis for randomized controlled trials."
        )
        if len(vector) != 384:
            print(f"[FAIL] Expected 384 dimensions, got {len(vector)}.")
            return 1
        print(f"[OK] Local embedding vector received (dimension={len(vector)}).")
    except Exception as exc:
        print(f"[FAIL] Provider check failed: {exc}")
        return 1

    print("\n[SUCCESS] Groq and MiniLM provider checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
