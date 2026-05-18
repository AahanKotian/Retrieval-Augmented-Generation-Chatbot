"""
core/rag_chain.py — RAG pipeline orchestrator.

Ties together:
  1. Retrieval   — embed query → search vector store → get top-k chunks
  2. Augmentation — build a context-rich prompt with cited sources
  3. Generation  — call LLM with context → return answer + sources

Usage:
    from core.rag_chain import RAGChain
    chain = RAGChain()
    response = chain.query(
        question="What is the net profit?",
        document_id="abc123",
        conversation_history=[...]
    )
    print(response.answer)
    print(response.sources)
"""

import re
import time
from dataclasses import dataclass, field
from typing import Optional

from config import settings
from core.embeddings import EmbeddingModel
from core.vector_store import VectorStore, SearchResult


# ─────────────────────────────────────────────
# Response dataclass
# ─────────────────────────────────────────────

@dataclass
class RAGResponse:
    answer: str
    sources: list[dict]           # [{chunk_index, text_snippet, score}, ...]
    query: str
    document_id: str
    retrieval_time_ms: float
    generation_time_ms: float
    chunks_used: int
    model: str


@dataclass
class ConversationTurn:
    role: str   # "user" | "assistant"
    content: str


# ─────────────────────────────────────────────
# RAG Chain
# ─────────────────────────────────────────────

class RAGChain:
    """
    Full RAG pipeline: Retrieve → Augment → Generate.

    Supports multi-turn conversation with a condensed history window.
    """

    SYSTEM_PROMPT = """You are a precise document assistant. Answer questions using ONLY the provided document excerpts.

Rules:
- Ground every claim in the provided context.
- If the context doesn't contain the answer, say so clearly — do not guess.
- Cite sources inline using [Chunk N] notation.
- Be concise but complete.
- If the question is a follow-up, consider the conversation history.

Context excerpts are labelled [Chunk 1], [Chunk 2], etc."""

    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        self.embedder = embedding_model or EmbeddingModel()
        self.store = vector_store or VectorStore()
        self._llm_client = None

    # ── Main entry point ─────────────────────────────────────────

    def query(
        self,
        question: str,
        document_id: str,
        conversation_history: list[ConversationTurn] | None = None,
    ) -> RAGResponse:
        """
        Run the full RAG pipeline for a user question.

        Args:
            question:             The user's question.
            document_id:          ID of the document to query against.
            conversation_history: Previous turns for multi-turn chat.

        Returns:
            RAGResponse with answer, sources, and timing info.
        """
        # 1. Embed the query
        t0 = time.perf_counter()
        query_vec = self.embedder.embed_query(question)
        retrieval_start = time.perf_counter()

        # 2. Retrieve relevant chunks
        chunks = self.store.search(
            query_vec,
            document_id=document_id,
            k=settings.top_k_chunks,
            use_mmr=settings.use_mmr,
            mmr_lambda=1.0 - settings.mmr_diversity,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        # 3. Build context string
        context = self._build_context(chunks)

        # 4. Build conversation messages
        messages = self._build_messages(
            question, context, conversation_history or []
        )

        # 5. Call LLM
        gen_start = time.perf_counter()
        answer, model_name = self._call_llm(messages)
        gen_ms = (time.perf_counter() - gen_start) * 1000

        # 6. Build source references
        sources = [
            {
                "chunk_index": c.chunk_index,
                "text_snippet": c.text[:200] + ("…" if len(c.text) > 200 else ""),
                "score": c.score,
                "page": c.metadata.get("page"),
            }
            for c in chunks
        ]

        return RAGResponse(
            answer=answer,
            sources=sources,
            query=question,
            document_id=document_id,
            retrieval_time_ms=round(retrieval_ms, 1),
            generation_time_ms=round(gen_ms, 1),
            chunks_used=len(chunks),
            model=model_name,
        )

    # ── Context building ─────────────────────────────────────────

    @staticmethod
    def _build_context(chunks: list[SearchResult]) -> str:
        """Format retrieved chunks into a numbered context block."""
        if not chunks:
            return "No relevant context found in the document."
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(f"[Chunk {i}] (relevance: {chunk.score:.2f})\n{chunk.text}")
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _build_messages(
        question: str,
        context: str,
        history: list[ConversationTurn],
        max_history_turns: int = 4,
    ) -> list[dict]:
        """
        Assemble the message list for the LLM.

        Structure:
            [system] → [history (last N turns)] → [user with context]
        """
        messages = []

        # Recent conversation history (last N turns)
        recent = history[-(max_history_turns * 2):]
        for turn in recent:
            messages.append({"role": turn.role, "content": turn.content})

        # Current user message with context injected
        user_content = (
            f"Document excerpts:\n\n{context}\n\n"
            f"---\n\nQuestion: {question}"
        )
        messages.append({"role": "user", "content": user_content})
        return messages

    # ── LLM calls ────────────────────────────────────────────────

    def _call_llm(self, messages: list[dict]) -> tuple[str, str]:
        """Dispatch to the configured LLM provider."""
        if settings.llm_provider == "openai":
            return self._call_openai(messages)
        return self._call_anthropic(messages)

    def _call_openai(self, messages: list[dict]) -> tuple[str, str]:
        import openai
        client = openai.OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "system", "content": self.SYSTEM_PROMPT}] + messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        return response.choices[0].message.content, settings.openai_model

    def _call_anthropic(self, messages: list[dict]) -> tuple[str, str]:
        import anthropic
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=settings.anthropic_model,
            system=self.SYSTEM_PROMPT,
            messages=messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        return response.content[0].text, settings.anthropic_model

    # ── Demo mode (no API key) ────────────────────────────────────

    def query_demo(self, question: str, chunks: list[SearchResult]) -> str:
        """Return a demo answer when no LLM API key is configured."""
        if not chunks:
            return "I couldn't find relevant information in the document for that question."
        snippet = chunks[0].text[:300]
        return (
            f"**[Demo Mode — add an API key to .env for real answers]**\n\n"
            f"Based on the document, the most relevant passage is:\n\n"
            f"> {snippet}…\n\n"
            f"*Configure `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in your `.env` file "
            f"to get real AI-generated answers.*"
        )
