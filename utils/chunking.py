"""
utils/chunking.py — Text chunking strategies for RAG pipelines.

Three strategies:
  - fixed:      Split every N characters with overlap.
  - sentence:   Split on sentence boundaries (more natural).
  - recursive:  Try paragraph → sentence → word splits recursively (best quality).

Usage:
    from utils.chunking import chunk_text, ChunkingStrategy
    chunks = chunk_text(text, strategy="recursive", chunk_size=500, overlap=100)
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Literal


@dataclass
class TextChunk:
    """A single chunk of text with position metadata."""
    text: str
    chunk_index: int
    char_start: int
    char_end: int
    metadata: dict


ChunkingStrategy = Literal["fixed", "sentence", "recursive"]


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def chunk_text(
    text: str,
    strategy: ChunkingStrategy = "recursive",
    chunk_size: int = 500,
    overlap: int = 100,
    document_id: str = "",
    source: str = "",
) -> list[TextChunk]:
    """
    Split text into overlapping chunks for embedding.

    Args:
        text:        Raw document text.
        strategy:    "fixed", "sentence", or "recursive".
        chunk_size:  Target characters per chunk.
        overlap:     Characters of overlap between chunks.
        document_id: ID to include in chunk metadata.
        source:      Source filename to include in metadata.

    Returns:
        List of TextChunk objects.
    """
    if not text.strip():
        return []

    if strategy == "fixed":
        raw_chunks = _fixed_split(text, chunk_size, overlap)
    elif strategy == "sentence":
        raw_chunks = _sentence_split(text, chunk_size, overlap)
    else:  # recursive (default)
        raw_chunks = _recursive_split(text, chunk_size, overlap)

    results = []
    pos = 0
    for i, chunk_text in enumerate(raw_chunks):
        # Find where this chunk appears in the original text
        start = text.find(chunk_text[:50], pos)
        if start == -1:
            start = pos
        end = start + len(chunk_text)

        results.append(TextChunk(
            text=chunk_text,
            chunk_index=i,
            char_start=start,
            char_end=end,
            metadata={
                "document_id": document_id,
                "source": source,
                "chunk_index": i,
                "char_start": start,
                "char_end": end,
            },
        ))
        pos = max(0, end - overlap)

    return results


# ─────────────────────────────────────────────
# Splitting Strategies
# ─────────────────────────────────────────────

def _fixed_split(text: str, size: int, overlap: int) -> list[str]:
    """
    Simple fixed-size character splitting with overlap.
    Fast but may split mid-sentence.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def _sentence_split(text: str, size: int, overlap: int) -> list[str]:
    """
    Split text on sentence boundaries, then combine into size-aware chunks.
    Much more natural than fixed splitting.
    """
    # Split on sentence-ending punctuation followed by space/newline
    sentence_ends = re.compile(r'(?<=[.!?])\s+(?=[A-Z"])|(?<=\n)\n')
    sentences = sentence_ends.split(text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks = []
    current = []
    current_len = 0

    for sentence in sentences:
        slen = len(sentence)
        if current_len + slen > size and current:
            chunks.append(" ".join(current))
            # Keep last sentence(s) for overlap
            overlap_chars = 0
            overlap_sents = []
            for s in reversed(current):
                if overlap_chars + len(s) <= overlap:
                    overlap_sents.insert(0, s)
                    overlap_chars += len(s)
                else:
                    break
            current = overlap_sents
            current_len = overlap_chars

        current.append(sentence)
        current_len += slen

    if current:
        chunks.append(" ".join(current))

    return chunks


def _recursive_split(
    text: str,
    size: int,
    overlap: int,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Recursive character splitting: tries separators in order
    (paragraph → sentence → word), merging small chunks.

    This is the LangChain RecursiveCharacterTextSplitter approach
    implemented from scratch.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""]

    def split_with_sep(text: str, sep: str) -> list[str]:
        if sep == "":
            return list(text)
        parts = text.split(sep)
        return [p + (sep if i < len(parts) - 1 else "") for i, p in enumerate(parts)]

    def _split(text: str, seps: list[str]) -> list[str]:
        if len(text) <= size:
            return [text] if text.strip() else []

        sep = seps[0]
        parts = split_with_sep(text, sep)
        chunks = []
        current = ""

        for part in parts:
            if len(current) + len(part) <= size:
                current += part
            else:
                if current.strip():
                    if len(current) > size and len(seps) > 1:
                        chunks.extend(_split(current, seps[1:]))
                    else:
                        chunks.append(current.strip())
                current = part

        if current.strip():
            if len(current) > size and len(seps) > 1:
                chunks.extend(_split(current, seps[1:]))
            else:
                chunks.append(current.strip())

        return chunks

    raw = _split(text, separators)

    # Merge tiny chunks into neighbours
    merged = []
    buf = ""
    for chunk in raw:
        if len(buf) + len(chunk) <= size:
            buf += " " + chunk if buf else chunk
        else:
            if buf:
                merged.append(buf.strip())
            buf = chunk
    if buf:
        merged.append(buf.strip())

    # Add overlap by prepending tail of previous chunk
    overlapped = []
    for i, chunk in enumerate(merged):
        if i == 0 or overlap == 0:
            overlapped.append(chunk)
        else:
            prev = merged[i - 1]
            tail = prev[-overlap:] if len(prev) > overlap else prev
            overlapped.append(tail + " " + chunk)

    return overlapped
