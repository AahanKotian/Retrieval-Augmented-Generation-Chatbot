# 🗃️ RAG Chatbot — Document Q&A

Upload any PDF and chat with it. The bot finds the most relevant passages using **vector similarity search** and answers questions grounded in your document — with source citations.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=flat-square&logo=fastapi)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 🧠 How RAG Works

```
User Question
     │
     ▼
Embed question → query vector
     │
     ▼
ChromaDB / FAISS vector search → top-k relevant chunks
     │
     ▼
Inject chunks as context into LLM prompt
     │
     ▼
LLM generates grounded answer with citations
```

Without RAG, the LLM only knows what it was trained on.
With RAG, it answers from *your* documents — no hallucinations about content it hasn't seen.

---

## 🏗️ Project Structure

```
rag-chatbot/
├── core/
│   ├── document_processor.py   # PDF/TXT/DOCX → chunks pipeline
│   ├── embeddings.py           # Sentence-transformer embeddings
│   ├── vector_store.py         # ChromaDB + FAISS vector store
│   └── rag_chain.py            # RAG orchestration + LLM calls
├── api/
│   └── routes.py               # FastAPI endpoints
├── web/
│   ├── static/css/style.css
│   ├── static/js/app.js
│   └── templates/index.html
├── utils/
│   ├── chunking.py             # Text chunking strategies
│   └── helpers.py
├── tests/
│   └── test_rag.py
├── scripts/
│   └── ingest.py               # CLI: ingest a PDF from terminal
├── main.py                     # App entry point
├── config.py                   # All configuration
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/yourusername/rag-chatbot.git
cd rag-chatbot
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env — add your OpenAI or Anthropic API key
```

### 3. Run

```bash
python main.py
# Open http://localhost:8000
```

### 4. Or with Docker

```bash
docker-compose up --build
```

---

## ⚙️ Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `anthropic` |
| `OPENAI_API_KEY` | — | OpenAI key (GPT-4o) |
| `ANTHROPIC_API_KEY` | — | Anthropic key (Claude) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K_CHUNKS` | `5` | Chunks retrieved per query |
| `VECTOR_STORE` | `chroma` | `chroma` or `faiss` |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |

---

## 🔌 API Reference

### Upload a document
```bash
POST /api/documents/upload
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@report.pdf"
```

### Chat
```bash
POST /api/chat
{
  "message": "What were the key findings?",
  "document_id": "abc123",
  "conversation_id": "conv_001"
}
```

### List documents
```bash
GET /api/documents
```

---

## 🧪 Key RAG Concepts Demonstrated

- **Chunking strategies**: Fixed-size, sentence-aware, and recursive character splitting
- **Embedding models**: `all-MiniLM-L6-v2` (fast) and `text-embedding-3-small` (accurate)
- **Vector stores**: ChromaDB (persistent) and FAISS (in-memory, fast)
- **Retrieval**: Cosine similarity with MMR (Maximum Marginal Relevance) for diversity
- **Context injection**: Structured prompts with chunk citations
- **Conversation memory**: Multi-turn chat with condensed history

---

## 📄 License

MIT
