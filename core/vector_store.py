"""
core/vector_store.py — Vector store abstraction over ChromaDB and FAISS.

ChromaDB: Persistent, great for development and small-medium deployments.
FAISS:    In-memory, blazing fast for pure similarity search.

Usage:
    from core.vector_store import VectorStore
    store = VectorStore()
    store.add_chunks(chunks, embeddings, document_id="doc_abc")
    results = store.search(query_embedding, document_id="doc_abc", k=5)
"""

import json
import os
import pickle
from pathlib import Path
from typing import Optional
import numpy as np

from config import settings
from utils.chunking import TextChunk


# ─────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────

class SearchResult:
    """A single retrieved chunk with its similarity score."""
    __slots__ = ("text", "chunk_index", "score", "metadata")

    def __init__(self, text: str, chunk_index: int, score: float, metadata: dict):
        self.text = text
        self.chunk_index = chunk_index
        self.score = score
        self.metadata = metadata

    def __repr__(self):
        return f"SearchResult(score={self.score:.3f}, chunk={self.chunk_index}, text={self.text[:60]!r})"


# ─────────────────────────────────────────────
# VectorStore
# ─────────────────────────────────────────────

class VectorStore:
    """
    Unified vector store interface.
    Backend chosen by settings.vector_store ("chroma" or "faiss").
    """

    def __init__(self):
        self.backend = settings.vector_store
        if self.backend == "chroma":
            self._store = ChromaStore()
        else:
            self._store = FAISSStore()
        print(f"🗄️  Vector store: {self.backend}")

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: np.ndarray,
        document_id: str,
    ) -> None:
        """Add text chunks and their embeddings to the store."""
        self._store.add_chunks(chunks, embeddings, document_id)

    def search(
        self,
        query_embedding: np.ndarray,
        document_id: str,
        k: int = 5,
        use_mmr: bool = True,
        mmr_lambda: float = 0.7,
    ) -> list[SearchResult]:
        """
        Retrieve the top-k most relevant chunks.

        If use_mmr=True, applies Maximum Marginal Relevance to
        balance relevance with diversity (avoids repetitive chunks).
        """
        # Fetch more candidates for MMR
        fetch_k = k * 3 if use_mmr else k
        candidates = self._store.search(query_embedding, document_id, fetch_k)

        if use_mmr and len(candidates) > k:
            return self._mmr_rerank(query_embedding, candidates, k, mmr_lambda)
        return candidates[:k]

    def delete_document(self, document_id: str) -> None:
        """Remove all chunks belonging to a document."""
        self._store.delete_document(document_id)

    def get_document_ids(self) -> list[str]:
        """List all document IDs in the store."""
        return self._store.get_document_ids()

    def chunk_count(self, document_id: str) -> int:
        """Return number of chunks for a document."""
        return self._store.chunk_count(document_id)

    # ── MMR ───────────────────────────────────────────────────────

    @staticmethod
    def _mmr_rerank(
        query_vec: np.ndarray,
        candidates: list[SearchResult],
        k: int,
        lambda_mult: float,
    ) -> list[SearchResult]:
        """
        Maximum Marginal Relevance reranking.

        Selects items that are both relevant (high similarity to query)
        and diverse (low similarity to already-selected items).

        lambda_mult=1.0 → pure relevance, 0.0 → pure diversity.
        """
        # We need embeddings for MMR; use scores as a proxy
        # (real MMR uses actual vectors, but this is a lightweight version)
        selected: list[SearchResult] = []
        remaining = list(candidates)

        while len(selected) < k and remaining:
            if not selected:
                # First pick: highest score
                best = max(remaining, key=lambda r: r.score)
            else:
                # Subsequent picks: balance relevance vs redundancy
                def mmr_score(result: SearchResult) -> float:
                    relevance = result.score
                    # Penalise if text overlaps with already-selected
                    max_sim = max(
                        _text_similarity(result.text, s.text)
                        for s in selected
                    )
                    return lambda_mult * relevance - (1 - lambda_mult) * max_sim

                best = max(remaining, key=mmr_score)

            selected.append(best)
            remaining.remove(best)

        return selected


def _text_similarity(a: str, b: str) -> float:
    """Quick Jaccard similarity on word sets."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


# ─────────────────────────────────────────────
# ChromaDB Backend
# ─────────────────────────────────────────────

class ChromaStore:
    def __init__(self):
        import chromadb
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_persist_dir)
        )
        self._collections: dict[str, object] = {}

    def _collection(self, document_id: str):
        """Get or create a ChromaDB collection for a document."""
        safe_id = f"doc_{document_id}"
        if safe_id not in self._collections:
            self._collections[safe_id] = self._client.get_or_create_collection(
                name=safe_id,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[safe_id]

    def add_chunks(self, chunks: list[TextChunk], embeddings: np.ndarray, document_id: str):
        col = self._collection(document_id)
        col.add(
            ids=[f"{document_id}_chunk_{c.chunk_index}" for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        print(f"   ✅ Stored {len(chunks)} chunks in ChromaDB (doc: {document_id})")

    def search(self, query_embedding: np.ndarray, document_id: str, k: int) -> list[SearchResult]:
        col = self._collection(document_id)
        count = col.count()
        if count == 0:
            return []
        k = min(k, count)
        results = col.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
        )
        output = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            score = 1.0 - dist   # ChromaDB returns cosine distance; convert to similarity
            output.append(SearchResult(
                text=doc,
                chunk_index=meta.get("chunk_index", i),
                score=round(score, 4),
                metadata=meta,
            ))
        return output

    def delete_document(self, document_id: str):
        safe_id = f"doc_{document_id}"
        try:
            self._client.delete_collection(safe_id)
            self._collections.pop(safe_id, None)
        except Exception:
            pass

    def get_document_ids(self) -> list[str]:
        cols = self._client.list_collections()
        return [c.name.replace("doc_", "", 1) for c in cols]

    def chunk_count(self, document_id: str) -> int:
        try:
            return self._collection(document_id).count()
        except Exception:
            return 0


# ─────────────────────────────────────────────
# FAISS Backend
# ─────────────────────────────────────────────

class FAISSStore:
    def __init__(self):
        self._indices: dict[str, object] = {}
        self._texts: dict[str, list[str]] = {}
        self._metas: dict[str, list[dict]] = {}
        self._load_all()

    def _index_path(self, document_id: str) -> Path:
        return settings.faiss_index_dir / f"{document_id}.faiss"

    def _meta_path(self, document_id: str) -> Path:
        return settings.faiss_index_dir / f"{document_id}.meta.pkl"

    def _load_all(self):
        """Load any persisted FAISS indices on startup."""
        for p in settings.faiss_index_dir.glob("*.faiss"):
            doc_id = p.stem
            self._load_index(doc_id)

    def _load_index(self, document_id: str):
        try:
            import faiss
            idx_path = self._index_path(document_id)
            meta_path = self._meta_path(document_id)
            if idx_path.exists() and meta_path.exists():
                self._indices[document_id] = faiss.read_index(str(idx_path))
                with open(meta_path, "rb") as f:
                    data = pickle.load(f)
                self._texts[document_id] = data["texts"]
                self._metas[document_id] = data["metas"]
        except Exception as e:
            print(f"   ⚠️  Could not load FAISS index {document_id}: {e}")

    def add_chunks(self, chunks: list[TextChunk], embeddings: np.ndarray, document_id: str):
        import faiss
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)   # Inner product = cosine for normalized vectors
        index.add(embeddings.astype(np.float32))

        self._indices[document_id] = index
        self._texts[document_id] = [c.text for c in chunks]
        self._metas[document_id] = [c.metadata for c in chunks]

        # Persist
        faiss.write_index(index, str(self._index_path(document_id)))
        with open(self._meta_path(document_id), "wb") as f:
            pickle.dump({"texts": self._texts[document_id], "metas": self._metas[document_id]}, f)

        print(f"   ✅ Stored {len(chunks)} chunks in FAISS (doc: {document_id})")

    def search(self, query_embedding: np.ndarray, document_id: str, k: int) -> list[SearchResult]:
        if document_id not in self._indices:
            return []
        index = self._indices[document_id]
        k = min(k, index.ntotal)
        q = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = index.search(q, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(SearchResult(
                text=self._texts[document_id][idx],
                chunk_index=self._metas[document_id][idx].get("chunk_index", idx),
                score=round(float(score), 4),
                metadata=self._metas[document_id][idx],
            ))
        return results

    def delete_document(self, document_id: str):
        self._indices.pop(document_id, None)
        self._texts.pop(document_id, None)
        self._metas.pop(document_id, None)
        for p in [self._index_path(document_id), self._meta_path(document_id)]:
            p.unlink(missing_ok=True)

    def get_document_ids(self) -> list[str]:
        return list(self._indices.keys())

    def chunk_count(self, document_id: str) -> int:
        if document_id not in self._indices:
            return 0
        return self._indices[document_id].ntotal
