"""
tests/test_rag.py — Test suite for the RAG pipeline.

Run: pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import tempfile
import pytest
import numpy as np


# ─────────────────────────────────────────────
# Chunking tests
# ─────────────────────────────────────────────

from utils.chunking import chunk_text, TextChunk

SAMPLE_TEXT = """
Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that enables systems to learn
from data without being explicitly programmed. It focuses on developing algorithms
that can access data and use it to learn for themselves.

Types of Machine Learning

There are three main types: supervised learning, unsupervised learning, and
reinforcement learning. Supervised learning uses labeled training data.
Unsupervised learning finds patterns in unlabeled data.
Reinforcement learning trains agents through rewards and penalties.

Applications

Machine learning has many applications including image recognition, natural language
processing, recommendation systems, fraud detection, and autonomous vehicles.
"""


class TestChunking:
    def test_fixed_split_returns_chunks(self):
        chunks = chunk_text(SAMPLE_TEXT, strategy="fixed", chunk_size=200, overlap=40)
        assert len(chunks) > 0
        assert all(isinstance(c, TextChunk) for c in chunks)

    def test_sentence_split_returns_chunks(self):
        chunks = chunk_text(SAMPLE_TEXT, strategy="sentence", chunk_size=300, overlap=50)
        assert len(chunks) > 0
        assert all(len(c.text) > 0 for c in chunks)

    def test_recursive_split_returns_chunks(self):
        chunks = chunk_text(SAMPLE_TEXT, strategy="recursive", chunk_size=300, overlap=60)
        assert len(chunks) > 0

    def test_chunk_has_metadata(self):
        chunks = chunk_text(SAMPLE_TEXT, strategy="recursive",
                            document_id="test_doc", source="test.txt")
        assert chunks[0].metadata["document_id"] == "test_doc"
        assert chunks[0].metadata["source"] == "test.txt"

    def test_empty_text_returns_empty(self):
        chunks = chunk_text("   ", strategy="recursive")
        assert chunks == []

    def test_chunk_indices_sequential(self):
        chunks = chunk_text(SAMPLE_TEXT, strategy="fixed", chunk_size=200, overlap=0)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_overlap_creates_shared_content(self):
        """With overlap, adjacent chunks should share some words."""
        chunks = chunk_text(SAMPLE_TEXT, strategy="fixed", chunk_size=200, overlap=80)
        if len(chunks) >= 2:
            words_a = set(chunks[0].text.lower().split())
            words_b = set(chunks[1].text.lower().split())
            # Some overlap expected
            assert len(words_a & words_b) > 0


# ─────────────────────────────────────────────
# Document processor tests
# ─────────────────────────────────────────────

from core.document_processor import DocumentProcessor

class TestDocumentProcessor:
    def test_process_txt_file(self):
        proc = DocumentProcessor()
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as f:
            f.write("Hello world.\nThis is a test document.\nWith multiple lines.")
            path = f.name
        try:
            result = proc.process(path, "test.txt")
            assert result.text == "Hello world.\nThis is a test document.\nWith multiple lines."
            assert result.file_type == "txt"
            assert result.char_count > 0
            assert len(result.document_id) == 16
        finally:
            os.unlink(path)

    def test_process_md_file(self):
        proc = DocumentProcessor()
        with tempfile.NamedTemporaryFile(suffix=".md", mode="w", delete=False) as f:
            f.write("# Title\n\nContent paragraph.")
            path = f.name
        try:
            result = proc.process(path)
            assert "Title" in result.text
            assert result.file_type == "md"
        finally:
            os.unlink(path)

    def test_unsupported_extension_raises(self):
        proc = DocumentProcessor()
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            path = f.name
        try:
            with pytest.raises(ValueError, match="Unsupported file type"):
                proc.process(path)
        finally:
            os.unlink(path)

    def test_stable_document_id(self):
        """Same content → same document ID."""
        proc = DocumentProcessor()
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False) as f:
            f.write("Same content.")
            path = f.name
        try:
            r1 = proc.process(path)
            r2 = proc.process(path)
            assert r1.document_id == r2.document_id
        finally:
            os.unlink(path)

    def test_clean_text_removes_control_chars(self):
        dirty = "Hello\x00World\x01\nFoo\n\n\n\nBar"
        clean = DocumentProcessor._clean_text(dirty)
        assert "\x00" not in clean
        assert "\x01" not in clean
        assert "\n\n\n" not in clean


# ─────────────────────────────────────────────
# Vector store tests (FAISS backend)
# ─────────────────────────────────────────────

from unittest.mock import patch, MagicMock
from core.vector_store import VectorStore, SearchResult, _text_similarity


class TestTextSimilarity:
    def test_identical_texts(self):
        assert _text_similarity("hello world", "hello world") == 1.0

    def test_no_overlap(self):
        assert _text_similarity("hello world", "foo bar") == 0.0

    def test_partial_overlap(self):
        score = _text_similarity("the quick brown fox", "the quick fox")
        assert 0 < score < 1.0

    def test_empty_string(self):
        assert _text_similarity("", "hello") == 0.0


class TestVectorStoreFAISS:
    """Test FAISS backend in isolation."""

    def test_add_and_search(self, tmp_path):
        from core.vector_store import FAISSStore
        import config
        # Patch dirs to use temp
        orig = config.settings.faiss_index_dir
        config.settings.faiss_index_dir = tmp_path

        store = FAISSStore()
        dim = 4
        embeddings = np.random.rand(3, dim).astype(np.float32)
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        chunks = [
            TextChunk("First chunk text", i, 0, 10, {"chunk_index": i, "document_id": "d1"})
            for i in range(3)
        ]
        store.add_chunks(chunks, embeddings, "d1")

        query = embeddings[0]
        results = store.search(query, "d1", k=2)
        assert len(results) == 2
        assert all(isinstance(r, SearchResult) for r in results)
        assert results[0].score >= results[1].score   # sorted by score

        config.settings.faiss_index_dir = orig

    def test_delete_document(self, tmp_path):
        from core.vector_store import FAISSStore
        import config
        orig = config.settings.faiss_index_dir
        config.settings.faiss_index_dir = tmp_path

        store = FAISSStore()
        dim = 4
        embeddings = np.ones((2, dim), dtype=np.float32) / 2
        chunks = [TextChunk(f"chunk {i}", i, 0, 10, {"chunk_index": i}) for i in range(2)]
        store.add_chunks(chunks, embeddings, "del_test")

        assert store.chunk_count("del_test") == 2
        store.delete_document("del_test")
        assert store.chunk_count("del_test") == 0

        config.settings.faiss_index_dir = orig


# ─────────────────────────────────────────────
# RAG Chain tests
# ─────────────────────────────────────────────

from core.rag_chain import RAGChain, ConversationTurn
from core.vector_store import SearchResult


class TestRAGChain:
    def test_build_context_empty(self):
        ctx = RAGChain._build_context([])
        assert "No relevant" in ctx

    def test_build_context_with_chunks(self):
        chunks = [
            SearchResult("This is chunk A", 0, 0.95, {}),
            SearchResult("This is chunk B", 1, 0.82, {}),
        ]
        ctx = RAGChain._build_context(chunks)
        assert "[Chunk 1]" in ctx
        assert "[Chunk 2]" in ctx
        assert "chunk A" in ctx

    def test_build_messages_no_history(self):
        msgs = RAGChain._build_messages("What is ML?", "Some context", [])
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        assert "What is ML?" in msgs[0]["content"]
        assert "Some context" in msgs[0]["content"]

    def test_build_messages_with_history(self):
        history = [
            ConversationTurn("user", "First question"),
            ConversationTurn("assistant", "First answer"),
        ]
        msgs = RAGChain._build_messages("Follow-up?", "ctx", history)
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "First question"
        assert msgs[-1]["role"] == "user"
        assert "Follow-up?" in msgs[-1]["content"]

    def test_demo_mode_with_chunks(self):
        chain = RAGChain.__new__(RAGChain)
        chunks = [SearchResult("Important finding in the document", 0, 0.9, {})]
        answer = chain.query_demo("What did they find?", chunks)
        assert "Demo Mode" in answer
        assert "Important finding" in answer

    def test_demo_mode_no_chunks(self):
        chain = RAGChain.__new__(RAGChain)
        answer = chain.query_demo("What?", [])
        assert "couldn't find" in answer.lower()
