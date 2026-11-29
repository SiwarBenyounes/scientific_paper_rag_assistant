"""Local Sentence Transformers embedder for the MiniLM retrieval index."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import Any

from backend.config import Settings, get_settings


class SentenceTransformerEmbedder:
    """Encode query and document text with normalized MiniLM vectors."""

    def __init__(self, *, settings: Settings | None = None, model: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = model
        self._model_load_lock = Lock()
        self._encode_lock = Lock()
        self._cache_lock = Lock()
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._cache_size = 4096

    def _get_model(self) -> Any:
        if self._model is None:
            with self._model_load_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(
                        self.settings.local_embedding_model,
                        device="cpu",
                    )
        return self._model

    def warmup(self) -> None:
        """Load local model weights before the first user upload."""
        self._get_model()

    def _encode(self, texts: list[str]) -> list[tuple[float, ...]]:
        with self._encode_lock:
            vectors = self._get_model().encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return [tuple(float(value) for value in vector) for vector in vectors]

    def _embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
        if missing:
            vectors = self._encode(missing)
            with self._cache_lock:
                for text, vector in zip(missing, vectors):
                    self._cache[text] = vector
                    self._cache.move_to_end(text)
                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
        with self._cache_lock:
            result = []
            for text in texts:
                vector = self._cache[text]
                self._cache.move_to_end(text)
                result.append(list(vector))
            return result

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """Embed in batches to avoid memory spikes on large ingests."""
        if not texts:
            return []
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            results.extend(self._embed_many(texts[i : i + batch_size]))
        return results

    def embed_query(self, query: str) -> list[float]:
        return self._embed_many([query])[0]
