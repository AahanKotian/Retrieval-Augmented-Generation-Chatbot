"""
core/document_processor.py — Parse documents into raw text.

Supports: PDF, TXT, Markdown, DOCX

Usage:
    from core.document_processor import DocumentProcessor
    processor = DocumentProcessor()
    result = processor.process("path/to/file.pdf")
    # result.text, result.metadata, result.page_count
"""

import hashlib
import mimetypes
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class DocumentResult:
    """Result of processing a document."""
    document_id: str
    filename: str
    file_type: str
    text: str
    page_count: int
    char_count: int
    metadata: dict = field(default_factory=dict)


class DocumentProcessor:
    """
    Extracts text from PDF, TXT, Markdown, and DOCX files.

    The extracted text is then passed to a chunker before embedding.
    """

    SUPPORTED = {".pdf", ".txt", ".md", ".docx"}

    def process(self, file_path: str | Path, original_filename: str = "") -> DocumentResult:
        """
        Process a document file and return extracted text + metadata.

        Args:
            file_path: Path to the file on disk.
            original_filename: Original filename (for display).

        Returns:
            DocumentResult with text and metadata.
        """
        path = Path(file_path)
        ext = path.suffix.lower()
        fname = original_filename or path.name

        if ext not in self.SUPPORTED:
            raise ValueError(
                f"Unsupported file type: {ext}. Supported: {', '.join(self.SUPPORTED)}"
            )

        doc_id = self._make_id(path)

        if ext == ".pdf":
            text, page_count = self._parse_pdf(path)
        elif ext == ".docx":
            text, page_count = self._parse_docx(path)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            page_count = text.count("\n\n") + 1

        text = self._clean_text(text)

        return DocumentResult(
            document_id=doc_id,
            filename=fname,
            file_type=ext.lstrip("."),
            text=text,
            page_count=page_count,
            char_count=len(text),
            metadata={
                "source": fname,
                "file_type": ext,
                "page_count": page_count,
                "char_count": len(text),
            },
        )

    # ── Parsers ───────────────────────────────────────────────────

    def _parse_pdf(self, path: Path) -> tuple[str, int]:
        """Extract text from a PDF. Falls back to pypdf if pdfplumber unavailable."""
        try:
            import pdfplumber
            pages = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    pages.append(page_text)
            return "\n\n".join(pages), len(pages)
        except ImportError:
            pass

        # Fallback: pypdf
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages), len(pages)
        except ImportError:
            raise ImportError(
                "Install PDF parsing: pip install pdfplumber  OR  pip install pypdf"
            )

    def _parse_docx(self, path: Path) -> tuple[str, int]:
        """Extract text from a DOCX file."""
        try:
            from docx import Document
            doc = Document(str(path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs), len(paragraphs) // 20 + 1
        except ImportError:
            raise ImportError("Install: pip install python-docx")

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _clean_text(text: str) -> str:
        """Remove common PDF artefacts and normalise whitespace."""
        import re
        # Remove null bytes and control characters (keep newlines/tabs)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        # Collapse 3+ newlines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove trailing spaces on lines
        text = "\n".join(line.rstrip() for line in text.splitlines())
        return text.strip()

    @staticmethod
    def _make_id(path: Path) -> str:
        """Generate a stable document ID from file content hash."""
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
