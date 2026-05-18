"""
rag/embedder.py — Embedding model abstraction.

Supports:
  - Local:  sentence-transformers (free, CPU-friendly)
  - OpenAI: text-embedding-3-small (best quality, ~$0.00002/1k tokens)

Usage:
    embedder = Embedder.from_env()
    vectors = embedder.embed_texts(["hello world", "foo bar"])
    query_vec = embedder.embed_query("what is the answer?")
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np


EmbedProvider = Literal["local", "openai"]


# ─────────────────────────────────────────────
# Abstract Base
# ─────────────────────────────────────────────

class BaseEmbedder(ABC):
    """Common interface for all embedding backends."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns list of float vectors."""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string (may use different instruction prefix)."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension."""
        ...

    @property
    @abstractmethod
    def provider(self) -> str:
        ...


# ─────────────────────────────────────────────
# Local: sentence-transformers
# ─────────────────────────────────────────────

class LocalEmbedder(BaseEmbedder):
    """
    Uses sentence-transformers for fully local embeddings.

    Recommended models:
      all-MiniLM-L6-v2       → 384 dims, 22M params, very fast
      all-mpnet-base-v2      → 768 dims, 110M params, best quality local
      BAAI/bge-small-en-v1.5 → 384 dims, strong retrieval benchmark
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        print(f"🔵 Loading local embedding model: {model_name}")
        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()
        self._model_name = model_name
        print(f"✅ Embedder ready — dim={self._dim}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch-encode with progress bar for large corpora."""
        show_progress = len(texts) > 20
        vecs = self._model.encode(
            texts,
            batch_size=64,
            show_progress_bar=show_progress,
            normalize_embeddings=True,   # cosine similarity = dot product
            convert_to_numpy=True,
        )
        return vecs.tolist()

    def embed_query(self, query: str) -> list[float]:
        vec = self._model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.tolist()

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def provider(self) -> str:
        return f"local:{self._model_name}"


# ─────────────────────────────────────────────
# OpenAI
# ─────────────────────────────────────────────

class OpenAIEmbedder(BaseEmbedder):
    """
    OpenAI text-embedding-3-small (1536 dims) or text-embedding-3-large (3072 dims).

    Much higher quality than local models, especially for cross-domain retrieval.
    Requires OPENAI_API_KEY.
    """

    _DIM_MAP = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI
        self._client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self._model  = model
        self._dim    = self._DIM_MAP.get(model, 1536)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # OpenAI API accepts up to 2048 texts per call
        BATCH = 512
        all_vecs = []
        for i in range(0, len(texts), BATCH):
            batch = texts[i : i + BATCH]
            resp = self._client.embeddings.create(model=self._model, input=batch)
            all_vecs.extend([item.embedding for item in resp.data])
        return all_vecs

    def embed_query(self, query: str) -> list[float]:
        resp = self._client.embeddings.create(model=self._model, input=[query])
        return resp.data[0].embedding

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def provider(self) -> str:
        return f"openai:{self._model}"


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

class Embedder:
    """Factory — instantiate the right embedder from environment config."""

    @staticmethod
    def from_env() -> BaseEmbedder:
        provider = os.getenv("EMBEDDING_MODEL", "local").lower()
        if provider == "openai":
            model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
            return OpenAIEmbedder(model=model)
        else:
            model = os.getenv("LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2")
            return LocalEmbedder(model_name=model)

    @staticmethod
    def local(model: str = "all-MiniLM-L6-v2") -> LocalEmbedder:
        return LocalEmbedder(model_name=model)

    @staticmethod
    def openai(model: str = "text-embedding-3-small") -> OpenAIEmbedder:
        return OpenAIEmbedder(model=model)
