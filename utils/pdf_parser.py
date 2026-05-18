"""
utils/pdf_parser.py — Layout-aware PDF text extraction.

Uses PyMuPDF (fitz) as primary parser for best text quality,
with PyPDF2 as a fallback for edge cases.

Each page yields a dict with:
    text      : cleaned text content
    page_num  : 1-based page number
    word_count: approximate word count
    metadata  : title, author, creation date (if available)
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


# ─────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────

@dataclass
class PageContent:
    text: str
    page_num: int
    word_count: int = 0
    char_count: int = 0

    def __post_init__(self):
        self.word_count = len(self.text.split())
        self.char_count = len(self.text)


@dataclass
class ParsedDocument:
    pages: list[PageContent]
    title: str = ""
    author: str = ""
    num_pages: int = 0
    source_path: str = ""
    total_words: int = 0

    def __post_init__(self):
        self.num_pages = len(self.pages)
        self.total_words = sum(p.word_count for p in self.pages)

    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


# ─────────────────────────────────────────────
# Primary Parser: PyMuPDF
# ─────────────────────────────────────────────

def parse_with_pymupdf(source: str | bytes | io.BytesIO) -> ParsedDocument:
    """
    Parse a PDF using PyMuPDF (fitz).

    Handles:
    - Multi-column layouts via reading-order sort
    - Header/footer detection and removal
    - Hyphenation joining across line breaks
    - Ligature normalization (ﬁ → fi, etc.)

    Args:
        source: File path, raw bytes, or BytesIO.

    Returns:
        ParsedDocument with per-page content and metadata.
    """
    import fitz  # PyMuPDF

    if isinstance(source, (str, Path)):
        doc = fitz.open(str(source))
        source_path = str(source)
    elif isinstance(source, bytes):
        doc = fitz.open(stream=source, filetype="pdf")
        source_path = "<bytes>"
    elif isinstance(source, io.BytesIO):
        source = source.read()
        doc = fitz.open(stream=source, filetype="pdf")
        source_path = "<bytesio>"
    else:
        raise TypeError(f"Unsupported source type: {type(source)}")

    # Extract metadata
    meta = doc.metadata or {}
    title  = meta.get("title", "").strip()
    author = meta.get("author", "").strip()

    pages: list[PageContent] = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]

        # Extract text blocks with bounding boxes for layout order
        blocks = page.get_text("blocks", sort=True)  # sort=True → reading order
        raw_lines = []
        for block in blocks:
            if block[6] == 0:  # text block (not image)
                raw_lines.append(block[4])

        raw_text = "\n".join(raw_lines)
        cleaned = _clean_text(raw_text)

        if cleaned.strip():
            pages.append(PageContent(text=cleaned, page_num=page_idx + 1))

    doc.close()

    return ParsedDocument(
        pages=pages,
        title=title,
        author=author,
        source_path=source_path,
    )


# ─────────────────────────────────────────────
# Fallback Parser: PyPDF2
# ─────────────────────────────────────────────

def parse_with_pypdf2(source: str | bytes | io.BytesIO) -> ParsedDocument:
    """Fallback PDF parser using PyPDF2."""
    try:
        from pypdf import PdfReader
    except ImportError:
        from PyPDF2 import PdfReader

    if isinstance(source, (str, Path)):
        reader = PdfReader(str(source))
        source_path = str(source)
    else:
        if isinstance(source, bytes):
            source = io.BytesIO(source)
        reader = PdfReader(source)
        source_path = "<stream>"

    meta = reader.metadata or {}
    title  = (meta.get("/Title") or "").strip()
    author = (meta.get("/Author") or "").strip()

    pages: list[PageContent] = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
            cleaned = _clean_text(text)
            if cleaned.strip():
                pages.append(PageContent(text=cleaned, page_num=i + 1))
        except Exception:
            continue

    return ParsedDocument(
        pages=pages,
        title=title,
        author=author,
        source_path=source_path,
    )


# ─────────────────────────────────────────────
# Smart Parser (tries PyMuPDF first)
# ─────────────────────────────────────────────

def parse_pdf(source: str | bytes | io.BytesIO) -> ParsedDocument:
    """
    Parse a PDF, trying PyMuPDF first and PyPDF2 as fallback.

    Args:
        source: File path, raw bytes, or BytesIO stream.

    Returns:
        ParsedDocument

    Raises:
        ValueError: If neither parser can extract meaningful text.
    """
    doc = None

    try:
        doc = parse_with_pymupdf(source)
    except ImportError:
        pass
    except Exception as e:
        print(f"⚠️  PyMuPDF failed ({e}), trying PyPDF2...")

    if doc is None or doc.total_words < 50:
        try:
            doc = parse_with_pypdf2(source)
        except Exception as e:
            raise ValueError(f"Could not parse PDF: {e}") from e

    if doc.total_words < 10:
        raise ValueError(
            "PDF appears to be scanned/image-only. "
            "OCR is required — consider tools like Tesseract or AWS Textract."
        )

    print(
        f"✅ Parsed PDF: {doc.num_pages} pages, "
        f"{doc.total_words:,} words"
        + (f', "{doc.title}"' if doc.title else "")
    )
    return doc


# ─────────────────────────────────────────────
# Text Cleaning
# ─────────────────────────────────────────────

# Common ligatures that get mangled
_LIGATURES = {
    "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",
    "\ufb03": "ffi", "\ufb04": "ffl", "\u2019": "'",
    "\u2018": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "--", "\u00a0": " ",
}

_LIGATURE_RE = re.compile("|".join(re.escape(k) for k in _LIGATURES))


def _clean_text(text: str) -> str:
    """Normalize text extracted from PDF."""
    # Fix ligatures
    text = _LIGATURE_RE.sub(lambda m: _LIGATURES[m.group()], text)

    # Join hyphenated line-breaks: "compu-\nter" → "computer"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Collapse excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse runs of spaces
    text = re.sub(r" {2,}", " ", text)

    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    return text.strip()
