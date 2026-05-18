"""
api/routes.py — FastAPI router with all REST endpoints.

Endpoints:
    POST   /api/documents/upload       Upload + ingest a document
    GET    /api/documents              List all documents
    DELETE /api/documents/{id}         Delete a document
    POST   /api/chat                   Send a chat message
    GET    /api/chat/{conv_id}/history  Get conversation history
    DELETE /api/chat/{conv_id}         Clear conversation
    GET    /api/health                 Health check
"""

import os
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import settings
from core.document_processor import DocumentProcessor
from core.embeddings import EmbeddingModel
from core.vector_store import VectorStore
from core.rag_chain import RAGChain, ConversationTurn
from utils.chunking import chunk_text

router = APIRouter()

# ── Shared singletons ────────────────────────────────────────────
_processor = DocumentProcessor()
_embedder  = EmbeddingModel()
_store     = VectorStore()
_chain     = RAGChain(embedding_model=_embedder, vector_store=_store)

# In-memory document registry and conversation store
_documents: dict[str, dict] = {}        # document_id → metadata
_conversations: dict[str, list] = {}    # conv_id → [ConversationTurn]


# ── Pydantic models ───────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    document_id: str
    conversation_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    conversation_id: str
    retrieval_time_ms: float
    generation_time_ms: float
    chunks_used: int
    model: str
    demo_mode: bool = False


# ── Document endpoints ────────────────────────────────────────────

@router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document (PDF, TXT, MD, DOCX).

    Pipeline:
      1. Save file to disk
      2. Extract text (DocumentProcessor)
      3. Chunk text (recursive splitter)
      4. Embed chunks (sentence-transformers)
      5. Store in vector DB (ChromaDB/FAISS)
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            400,
            f"Unsupported file type '{ext}'. Allowed: {', '.join(settings.allowed_extensions)}"
        )

    # Check size
    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(413, f"File too large. Max {settings.max_upload_mb}MB.")

    # Save to disk
    save_path = settings.upload_dir / file.filename
    with open(save_path, "wb") as f:
        f.write(content)

    t0 = time.perf_counter()

    try:
        # 1. Parse
        doc = _processor.process(save_path, original_filename=file.filename)

        if len(doc.text.strip()) < 50:
            raise HTTPException(422, "Document appears to be empty or unreadable.")

        # 2. Chunk
        chunks = chunk_text(
            doc.text,
            strategy=settings.chunking_strategy,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            document_id=doc.document_id,
            source=file.filename,
        )

        if not chunks:
            raise HTTPException(422, "Could not extract any text chunks from the document.")

        # 3. Embed
        texts = [c.text for c in chunks]
        embeddings = _embedder.embed(texts)

        # 4. Store
        _store.add_chunks(chunks, embeddings, doc.document_id)

        elapsed = (time.perf_counter() - t0) * 1000

        # Register document
        _documents[doc.document_id] = {
            "document_id": doc.document_id,
            "filename": file.filename,
            "file_type": doc.file_type,
            "page_count": doc.page_count,
            "char_count": doc.char_count,
            "chunk_count": len(chunks),
            "ingestion_time_ms": round(elapsed, 1),
            "upload_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        return _documents[doc.document_id]

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Processing failed: {str(e)}")


@router.get("/documents")
async def list_documents():
    """Return all ingested documents."""
    return {"documents": list(_documents.values())}


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """Delete a document and its vectors."""
    if document_id not in _documents:
        raise HTTPException(404, "Document not found.")
    _store.delete_document(document_id)
    _documents.pop(document_id, None)
    return {"deleted": document_id}


# ── Chat endpoints ────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Send a message and get a RAG-grounded answer.

    The response includes the answer, source chunks, and timing info.
    """
    if req.document_id not in _documents:
        raise HTTPException(
            404,
            f"Document '{req.document_id}' not found. Upload it first via /api/documents/upload"
        )

    conv_id = req.conversation_id or f"conv_{uuid.uuid4().hex[:8]}"
    history = _conversations.get(conv_id, [])

    # Check API key
    if not settings.has_llm_key:
        # Demo mode: retrieve chunks but return placeholder answer
        query_vec = _embedder.embed_query(req.message)
        chunks = _store.search(query_vec, req.document_id, k=settings.top_k_chunks)
        answer = _chain.query_demo(req.message, chunks)
        sources = [
            {
                "chunk_index": c.chunk_index,
                "text_snippet": c.text[:200] + ("…" if len(c.text) > 200 else ""),
                "score": c.score,
            }
            for c in chunks
        ]
        # Save to history
        _conversations.setdefault(conv_id, []).extend([
            ConversationTurn("user", req.message),
            ConversationTurn("assistant", answer),
        ])
        return ChatResponse(
            answer=answer,
            sources=sources,
            conversation_id=conv_id,
            retrieval_time_ms=0,
            generation_time_ms=0,
            chunks_used=len(chunks),
            model="demo",
            demo_mode=True,
        )

    # Real RAG query
    try:
        response = _chain.query(
            question=req.message,
            document_id=req.document_id,
            conversation_history=history,
        )
    except Exception as e:
        raise HTTPException(500, f"Generation failed: {str(e)}")

    # Update conversation history
    _conversations.setdefault(conv_id, []).extend([
        ConversationTurn("user", req.message),
        ConversationTurn("assistant", response.answer),
    ])

    return ChatResponse(
        answer=response.answer,
        sources=response.sources,
        conversation_id=conv_id,
        retrieval_time_ms=response.retrieval_time_ms,
        generation_time_ms=response.generation_time_ms,
        chunks_used=response.chunks_used,
        model=response.model,
    )


@router.get("/chat/{conversation_id}/history")
async def get_history(conversation_id: str):
    """Return full conversation history."""
    turns = _conversations.get(conversation_id, [])
    return {
        "conversation_id": conversation_id,
        "turns": [{"role": t.role, "content": t.content} for t in turns],
    }


@router.delete("/chat/{conversation_id}")
async def clear_conversation(conversation_id: str):
    """Clear a conversation's history."""
    _conversations.pop(conversation_id, None)
    return {"cleared": conversation_id}


# ── Health ────────────────────────────────────────────────────────

@router.get("/health")
async def health():
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "has_api_key": settings.has_llm_key,
        "vector_store": settings.vector_store,
        "embedding_model": settings.embedding_model,
        "documents_loaded": len(_documents),
    }
