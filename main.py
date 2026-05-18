"""
main.py — FastAPI application entry point.

Run:
    python main.py
    uvicorn main:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import HTMLResponse
from pathlib import Path

from api.routes import router
from config import settings

# ── App ───────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Chatbot",
    description="Document Q&A powered by Retrieval-Augmented Generation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files & templates ──────────────────────────────────────
WEB_DIR = Path(__file__).parent / "web"
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))

# ── Routes ────────────────────────────────────────────────────────
app.include_router(router, prefix="/api")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ── Entry ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print(f"\n🚀 RAG Chatbot starting at http://localhost:{settings.port}")
    print(f"   LLM provider : {settings.llm_provider}")
    print(f"   API key set  : {'✅' if settings.has_llm_key else '❌  (demo mode)'}")
    print(f"   Vector store : {settings.vector_store}")
    print(f"   Embedding    : {settings.embedding_model}\n")
    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=settings.debug)
