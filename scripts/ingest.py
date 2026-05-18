"""
scripts/ingest.py — CLI tool to ingest a document directly from the terminal.

Usage:
    python scripts/ingest.py path/to/document.pdf
    python scripts/ingest.py report.pdf --chunk-size 400 --strategy sentence
    python scripts/ingest.py *.txt --show-chunks
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import settings
from core.document_processor import DocumentProcessor
from core.embeddings import EmbeddingModel
from core.vector_store import VectorStore
from utils.chunking import chunk_text


def ingest(file_path: str, args) -> dict:
    """Full ingestion pipeline for a single file."""
    print(f"\n📄 Ingesting: {file_path}")
    print("─" * 50)

    # 1. Parse
    print("1️⃣  Parsing document…")
    processor = DocumentProcessor()
    doc = processor.process(file_path)
    print(f"   ✅ Extracted {doc.char_count:,} characters from {doc.page_count} pages")
    print(f"   Document ID: {doc.document_id}")

    # 2. Chunk
    print(f"\n2️⃣  Chunking (strategy={args.strategy}, size={args.chunk_size})…")
    chunks = chunk_text(
        doc.text,
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        document_id=doc.document_id,
        source=os.path.basename(file_path),
    )
    print(f"   ✅ Created {len(chunks)} chunks")

    if args.show_chunks:
        print("\n   First 3 chunks:")
        for c in chunks[:3]:
            preview = c.text[:120].replace("\n", " ")
            print(f"   [{c.chunk_index}] {preview}…")

    # 3. Embed
    print(f"\n3️⃣  Embedding chunks ({settings.embedding_model})…")
    t0 = time.perf_counter()
    embedder = EmbeddingModel()
    embeddings = embedder.embed([c.text for c in chunks])
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"   ✅ Embedded {len(chunks)} chunks in {elapsed:.0f}ms")
    print(f"   Embedding dim: {embeddings.shape[1]}")

    # 4. Store
    print(f"\n4️⃣  Storing in vector DB ({settings.vector_store})…")
    store = VectorStore()
    store.add_chunks(chunks, embeddings, doc.document_id)

    # 5. Quick test retrieval
    print("\n5️⃣  Testing retrieval…")
    test_query = "What is this document about?"
    q_vec = embedder.embed_query(test_query)
    results = store.search(q_vec, doc.document_id, k=2)
    print(f"   Query: '{test_query}'")
    for r in results:
        print(f"   ↳ [score={r.score:.3f}] {r.text[:100].replace(chr(10), ' ')}…")

    print("\n✅ Ingestion complete!")
    print(f"   Document ID : {doc.document_id}")
    print(f"   Chunks      : {len(chunks)}")
    print(f"   Start the server and use this ID to chat:\n")
    print(f'   POST /api/chat  {{"document_id": "{doc.document_id}", "message": "..."}}\n')

    return {
        "document_id": doc.document_id,
        "filename": os.path.basename(file_path),
        "chunk_count": len(chunks),
        "page_count": doc.page_count,
        "char_count": doc.char_count,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Ingest a document into the RAG vector store"
    )
    parser.add_argument("files", nargs="+", help="File(s) to ingest")
    parser.add_argument("--strategy", choices=["fixed", "sentence", "recursive"],
                        default=settings.chunking_strategy)
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--show-chunks", action="store_true",
                        help="Print first few chunks after splitting")
    args = parser.parse_args()

    results = []
    for f in args.files:
        if not os.path.exists(f):
            print(f"⚠️  File not found: {f}", file=sys.stderr)
            continue
        try:
            results.append(ingest(f, args))
        except Exception as e:
            print(f"❌ Failed to ingest {f}: {e}", file=sys.stderr)

    if len(results) > 1:
        print(f"\n📦 Ingested {len(results)} documents successfully.")


if __name__ == "__main__":
    main()
