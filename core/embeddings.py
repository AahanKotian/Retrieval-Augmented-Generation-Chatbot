"""
core/embeddings.py — Sentence-transformer embedding wrapper.

Supports local sentence-transformers and OpenAI's embedding API.

Usage:
    from core.embeddings import EmbeddingModel
    model = EmbeddingModel()
    vectors = model.embed(["Hello world", "Another sentence"])
"""

import os
import time
from typing import Optional
import numpy as np

from config import settings


class EmbeddingModel:
    """
    Unified embedding interface supporting:
      - sentence-transformers (local, free)
      - OpenAI text-embedding-3-small (API, higher quality)

    Auto-selects based on config.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.embedding_model
        self._model = None
        self._backend = self._detect_backend()
        print(f"🔵 Embedding backend: {self._backend} ({self.model_name})")

    def _detect_backend(self) -> str:
        """Choose backend: 'openai' if key present + model name matches, else 'local'."""
        if (
            settings.llm_provider == "openai"
            and settings.openai_api_key
            and "text-embedding" in self.model_name
        ):
            return "openai"
        return "local"

    def _load_local(self):
        """Lazy-load sentence-transformers model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            print(f"   Loading sentence-transformer: {self.model_name}...")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    # ── Public API ────────────────────────────────────────────────

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Embed a list of texts.

        Args:
            texts: List of strings to embed.
            batch_size: Batch size for local models.

        Returns:
            np.ndarray of shape (n, embedding_dim), float32.
        """
        if not texts:
            return np.array([], dtype=np.float32)

        # Clean texts
        texts = [t.strip().replace("\n", " ") for t in texts]

        if self._backend == "openai":
            return self._embed_openai(texts)
        return self._embed_local(texts, batch_size)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns shape (dim,)."""
        result = self.embed([query])
        return result[0]

    @property
    def dimension(self) -> int:
        """Return embedding dimensionality."""
        if self._backend == "openai":
            return 1536 if "small" in self.model_name else 3072
        model = self._load_local()
        return model.get_sentence_embedding_dimension()

    # ── Backends ──────────────────────────────────────────────────

    def _embed_local(self, texts: list[str], batch_size: int) -> np.ndarray:
        model = self._load_local()
        t0 = time.perf_counter()
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        if len(texts) > 1:
            print(f"   Embedded {len(texts)} chunks in {elapsed:.0f}ms")
        return vectors.astype(np.float32)

    def _embed_openai(self, texts: list[str]) -> np.ndarray:
        import openai
        client = openai.OpenAI(api_key=settings.openai_api_key)

        # OpenAI API has a token limit per request; batch in groups of 100
        all_vectors = []
        for i in range(0, len(texts), 100):
            batch = texts[i:i + 100]
            response = client.embeddings.create(
                model=self.model_name,
                input=batch,
            )
            vectors = [item.embedding for item in response.data]
            all_vectors.extend(vectors)

        arr = np.array(all_vectors, dtype=np.float32)
        # L2-normalize
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-8)
