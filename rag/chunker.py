"""
rag/chunker.py — Intelligent text chunking for RAG pipelines.

Strategies:
  - sliding_window : Fixed-size chunks with token overlap (default)
  - sentence       : Chunk at sentence boundaries to ~target size
  - paragraph      : Split on paragraph breaks, merge small ones

Each chunk carries full metadata for citation:
    doc_id, page_num, chunk_index, text, token_count, char_start
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

ChunkStrategy = Literal["sliding_window", "sentence", "paragraph"]


# ─────────────────────────────────────────────
# Data Structure
# ─────────────────────────────────────────────

@dataclass
class Chunk:
    text: str
    doc_id: str
    page_num: int
    chunk_index: int
    strategy: str = "sliding_window"
    token_count: int = 0
    char_start: int = 0        # character offset in full document text

    def __post_init__(self):
        if self.token_count == 0:
            self.token_count = _estimate_tokens(self.text)

    @property
    def metadata(self) -> dict:
        """Return dict for ChromaDB metadata field."""
        return {
            "doc_id":      self.doc_id,
            "page_num":    self.page_num,
            "chunk_index": self.chunk_index,
            "strategy":    self.strategy,
            "token_count": self.token_count,
            "char_start":  self.char_start,
        }

    @property
    def id(self) -> str:
        return f"{self.doc_id}_chunk_{self.chunk_index:05d}"


# ─────────────────────────────────────────────
# Token Estimation
# ─────────────────────────────────────────────

def _estimate_tokens(text: str) -> int:
    """
    Fast token count approximation (no tiktoken dependency needed at import).
    ~4 chars per token is a good heuristic for English.
    """
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────

def chunk_document(
    pages: list[dict],           # list of {"text": str, "page_num": int}
    doc_id: str,
    strategy: ChunkStrategy = "sliding_window",
    chunk_size: int  = 512,      # target tokens per chunk
    chunk_overlap: int = 64,     # overlap in tokens
) -> list[Chunk]:
    """
    Chunk a parsed document into overlapping text segments.

    Args:
        pages:         List of page dicts from ParsedDocument.
        doc_id:        Unique document identifier.
        strategy:      Chunking strategy to use.
        chunk_size:    Target chunk size in tokens.
        chunk_overlap: Overlap between consecutive chunks in tokens.

    Returns:
        List of Chunk objects, sorted by page then position.
    """
    if strategy == "sliding_window":
        return _sliding_window(pages, doc_id, chunk_size, chunk_overlap)
    elif strategy == "sentence":
        return _sentence_chunks(pages, doc_id, chunk_size, chunk_overlap)
    elif strategy == "paragraph":
        return _paragraph_chunks(pages, doc_id, chunk_size)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")


# ─────────────────────────────────────────────
# Strategy 1: Sliding Window (default)
# ─────────────────────────────────────────────

def _sliding_window(
    pages: list[dict],
    doc_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """
    Classic sliding-window chunking at the word level.

    Words per chunk ≈ chunk_size (treating 1 word ≈ 1.3 tokens).
    """
    words_per_chunk   = int(chunk_size / 1.3)
    words_overlap     = int(chunk_overlap / 1.3)
    stride            = max(1, words_per_chunk - words_overlap)

    chunks: list[Chunk] = []
    chunk_idx = 0
    char_offset = 0

    for page in pages:
        text     = page["text"]
        page_num = page["page_num"]
        words    = text.split()

        pos = 0
        while pos < len(words):
            window = words[pos : pos + words_per_chunk]
            chunk_text = " ".join(window)

            if chunk_text.strip():
                chunks.append(Chunk(
                    text=chunk_text,
                    doc_id=doc_id,
                    page_num=page_num,
                    chunk_index=chunk_idx,
                    strategy="sliding_window",
                    char_start=char_offset,
                ))
                chunk_idx += 1

            char_offset += len(chunk_text) + 1
            pos += stride

    return chunks


# ─────────────────────────────────────────────
# Strategy 2: Sentence-Aware Chunking
# ─────────────────────────────────────────────

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _sentence_chunks(
    pages: list[dict],
    doc_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """
    Split at sentence boundaries, accumulating until ~chunk_size tokens.
    Adds the last N sentences of the previous chunk as overlap context.
    """
    chunks: list[Chunk] = []
    chunk_idx   = 0
    overlap_buf: list[str] = []    # sentences carried over for context

    for page in pages:
        sentences = _SENTENCE_RE.split(page["text"])
        sentences = [s.strip() for s in sentences if s.strip()]

        current: list[str] = list(overlap_buf)
        current_tokens = sum(_estimate_tokens(s) for s in current)

        for sentence in sentences:
            sent_tokens = _estimate_tokens(sentence)

            if current_tokens + sent_tokens > chunk_size and current:
                chunk_text = " ".join(current)
                chunks.append(Chunk(
                    text=chunk_text,
                    doc_id=doc_id,
                    page_num=page["page_num"],
                    chunk_index=chunk_idx,
                    strategy="sentence",
                ))
                chunk_idx += 1

                # Keep last few sentences as overlap
                overlap_tokens = 0
                overlap_buf = []
                for s in reversed(current):
                    t = _estimate_tokens(s)
                    if overlap_tokens + t > chunk_overlap:
                        break
                    overlap_buf.insert(0, s)
                    overlap_tokens += t

                current       = list(overlap_buf)
                current_tokens = overlap_tokens

            current.append(sentence)
            current_tokens += sent_tokens

        # Flush remaining sentences for this page
        if current:
            chunks.append(Chunk(
                text=" ".join(current),
                doc_id=doc_id,
                page_num=page["page_num"],
                chunk_index=chunk_idx,
                strategy="sentence",
            ))
            chunk_idx += 1
            overlap_buf = []

    return chunks


# ─────────────────────────────────────────────
# Strategy 3: Paragraph Chunking
# ─────────────────────────────────────────────

def _paragraph_chunks(
    pages: list[dict],
    doc_id: str,
    chunk_size: int,
) -> list[Chunk]:
    """
    Split on blank lines, merging short paragraphs until ~chunk_size.
    Best for well-structured documents (reports, textbooks).
    """
    chunks: list[Chunk] = []
    chunk_idx = 0

    for page in pages:
        paragraphs = re.split(r"\n\s*\n", page["text"])
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        current = ""
        current_tokens = 0

        for para in paragraphs:
            para_tokens = _estimate_tokens(para)

            if current_tokens + para_tokens > chunk_size and current:
                chunks.append(Chunk(
                    text=current.strip(),
                    doc_id=doc_id,
                    page_num=page["page_num"],
                    chunk_index=chunk_idx,
                    strategy="paragraph",
                ))
                chunk_idx += 1
                current = ""
                current_tokens = 0

            current = f"{current}\n\n{para}" if current else para
            current_tokens += para_tokens

        if current.strip():
            chunks.append(Chunk(
                text=current.strip(),
                doc_id=doc_id,
                page_num=page["page_num"],
                chunk_index=chunk_idx,
                strategy="paragraph",
            ))
            chunk_idx += 1

    return chunks
