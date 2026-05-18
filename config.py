"""
config.py — Centralised configuration loaded from environment variables.

Usage:
    from config import settings
    print(settings.chunk_size)
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent


@dataclass
class Settings:
    # ── LLM ──────────────────────────────────────────────────────
    llm_provider: str = os.getenv("LLM_PROVIDER", "anthropic")   # "openai" | "anthropic"
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))

    # ── Embeddings ───────────────────────────────────────────────
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "384"))

    # ── Chunking ─────────────────────────────────────────────────
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    chunking_strategy: str = os.getenv("CHUNKING_STRATEGY", "recursive")  # "fixed" | "sentence" | "recursive"

    # ── Retrieval ────────────────────────────────────────────────
    top_k_chunks: int = int(os.getenv("TOP_K_CHUNKS", "5"))
    use_mmr: bool = os.getenv("USE_MMR", "true").lower() == "true"
    mmr_diversity: float = float(os.getenv("MMR_DIVERSITY", "0.3"))

    # ── Vector Store ─────────────────────────────────────────────
    vector_store: str = os.getenv("VECTOR_STORE", "chroma")       # "chroma" | "faiss"
    chroma_persist_dir: Path = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
    faiss_index_dir: Path = BASE_DIR / os.getenv("FAISS_INDEX_DIR", "faiss_index")

    # ── Documents ────────────────────────────────────────────────
    upload_dir: Path = BASE_DIR / "uploads"
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "50"))
    allowed_extensions: tuple = (".pdf", ".txt", ".md", ".docx")

    # ── Server ───────────────────────────────────────────────────
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    debug: bool = os.getenv("DEBUG", "1") == "1"

    def __post_init__(self):
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_index_dir.mkdir(parents=True, exist_ok=True)

    @property
    def has_llm_key(self) -> bool:
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        return bool(self.anthropic_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


settings = Settings()
