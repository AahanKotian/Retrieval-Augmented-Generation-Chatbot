"""
rag/vectorstore.py — ChromaDB vector store with FAISS fallback.

ChromaDB is the primary store: persistent, metadata-filterable, and
supports cosine similarity out of the box.

FAISS fallback is used when ChromaDB is unavailable (e.g. restricted
environments) — it's in-memory only.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SearchResult:
    text: str
    doc_id: str
    page_num: int
    chunk_index: int
    score: float                 # cosine similarity [0, 1]
    metadata: dict[str, Any]

    @property
    def citation(self) -> str:
        return f"[Page {self.page_num}, chunk {self.chunk_index}]"


# ─────────────────────────────────────────────
# ChromaDB Store
# ─────────────────────────────────────────────

class ChromaVectorStore:
    """
    Persistent vector store backed by ChromaDB.

    Each document gets its own collection, enabling per-document
    search without cross-contamination.
    """

    def __init__(self, persist_dir: str = "./data/chroma"):
        import chromadb
        from chromadb.config import Settings

        os.makedirs(persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collections: dict[str, Any] = {}

    def _get_or_create_collection(self, doc_id: str):
        """Get existing or create new collection for a document."""
        if doc_id not in self._collections:
            self._collections[doc_id] = self._client.get_or_create_collection(
                name=f"doc_{doc_id}",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[doc_id]

    def add_chunks(
        self,
        doc_id: str,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> int:
        """
        Add chunks to the vector store.

        Returns:
            Number of chunks stored.
        """
        collection = self._get_or_create_collection(doc_id)

        # ChromaDB requires string IDs
        ids = [f"{doc_id}_chunk_{i:05d}" for i in range(len(texts))]

        # Serialize nested metadata values (ChromaDB only accepts str/int/float/bool)
        clean_metas = []
        for m in metadatas:
            clean = {}
            for k, v in m.items():
                if isinstance(v, (str, int, float, bool)):
                    clean[k] = v
                else:
                    clean[k] = str(v)
            clean_metas.append(clean)

        # Upsert in batches (ChromaDB handles large sets well, but 500 is safe)
        BATCH = 500
        for i in range(0, len(texts), BATCH):
            collection.upsert(
                ids=ids[i : i + BATCH],
                documents=texts[i : i + BATCH],
                embeddings=embeddings[i : i + BATCH],
                metadatas=clean_metas[i : i + BATCH],
            )

        return len(texts)

    def search(
        self,
        doc_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """
        Search for the top-k most similar chunks.

        Returns:
            List of SearchResult sorted by descending similarity.
        """
        collection = self._get_or_create_collection(doc_id)

        count = collection.count()
        if count == 0:
            return []

        k = min(top_k, count)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        out: list[SearchResult] = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance is in [0, 2]; convert to similarity
            similarity = max(0.0, 1.0 - dist / 2.0)
            out.append(SearchResult(
                text=text,
                doc_id=meta.get("doc_id", doc_id),
                page_num=int(meta.get("page_num", 0)),
                chunk_index=int(meta.get("chunk_index", 0)),
                score=round(similarity, 4),
                metadata=meta,
            ))

        out.sort(key=lambda r: r.score, reverse=True)
        return out

    def delete_document(self, doc_id: str) -> bool:
        """Delete all chunks for a document."""
        try:
            self._client.delete_collection(f"doc_{doc_id}")
            self._collections.pop(doc_id, None)
            return True
        except Exception:
            return False

    def list_documents(self) -> list[str]:
        """List all ingested document IDs."""
        collections = self._client.list_collections()
        return [c.name.replace("doc_", "", 1) for c in collections
                if c.name.startswith("doc_")]

    def chunk_count(self, doc_id: str) -> int:
        try:
            return self._get_or_create_collection(doc_id).count()
        except Exception:
            return 0


# ─────────────────────────────────────────────
# FAISS Fallback (in-memory)
# ─────────────────────────────────────────────

class FAISSVectorStore:
    """
    In-memory FAISS vector store (no persistence).
    Used as fallback when ChromaDB is unavailable.
    """

    def __init__(self):
        self._indices: dict[str, Any] = {}     # doc_id → faiss.Index
        self._texts:   dict[str, list[str]] = {}
        self._metas:   dict[str, list[dict]] = {}

    def add_chunks(
        self,
        doc_id: str,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> int:
        try:
            import faiss
        except ImportError:
            raise ImportError("pip install faiss-cpu")

        vecs = np.array(embeddings, dtype=np.float32)
        dim  = vecs.shape[1]

        index = faiss.IndexFlatIP(dim)   # Inner product (cosine if normalized)
        faiss.normalize_L2(vecs)
        index.add(vecs)

        self._indices[doc_id] = index
        self._texts[doc_id]   = texts
        self._metas[doc_id]   = metadatas
        return len(texts)

    def search(
        self,
        doc_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        import faiss

        if doc_id not in self._indices:
            return []

        q = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(q)

        k = min(top_k, self._indices[doc_id].ntotal)
        scores, indices = self._indices[doc_id].search(q, k)

        out = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self._metas[doc_id][idx]
            out.append(SearchResult(
                text=self._texts[doc_id][idx],
                doc_id=doc_id,
                page_num=int(meta.get("page_num", 0)),
                chunk_index=int(meta.get("chunk_index", 0)),
                score=round(float(score), 4),
                metadata=meta,
            ))
        return out

    def delete_document(self, doc_id: str) -> bool:
        for store in (self._indices, self._texts, self._metas):
            store.pop(doc_id, None)
        return True

    def list_documents(self) -> list[str]:
        return list(self._indices.keys())

    def chunk_count(self, doc_id: str) -> int:
        return self._indices[doc_id].ntotal if doc_id in self._indices else 0


# ─────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────

def get_vector_store(persist_dir: str | None = None) -> ChromaVectorStore | FAISSVectorStore:
    """Return ChromaDB store (preferred) or FAISS as fallback."""
    persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
    try:
        return ChromaVectorStore(persist_dir=persist_dir)
    except ImportError:
        print("⚠️  ChromaDB not available — using in-memory FAISS store")
        return FAISSVectorStore()
