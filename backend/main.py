"""FastAPI entrypoint.

Run from the repo root so the pipeline packages import cleanly:

    uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from backend import demo  # noqa: E402
from backend.config import FIGURES_ROOT, STATIC_DIR  # noqa: E402
from backend.routes import chat, documents  # noqa: E402

_warm = {"text": False, "rerank": False, "clip": False}


def _warmup() -> None:
    """Load models and run one dummy inference each, so the first real
    question doesn't pay multi-second model-load and graph-init costs."""
    from indexing.embed_text import embed_text_query
    from retrieval.rerank import score_pairs

    t = time.perf_counter()
    embed_text_query("warmup")
    _warm["text"] = True
    score_pairs("warmup", ["warmup passage"])
    _warm["rerank"] = True
    print(f"[warmup] text + reranker ready in {time.perf_counter() - t:.1f}s")
    if os.environ.get("WARMUP_CLIP", "1") == "1":
        from indexing.embed_images import embed_image_query

        embed_image_query("warmup")
        _warm["clip"] = True
        print(f"[warmup] CLIP ready in {time.perf_counter() - t:.1f}s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_warmup, daemon=True).start()
    demo.start_cleanup()
    yield


app = FastAPI(title="Multimodal RAG API", version="2.0.0", lifespan=lifespan)

origins = {"http://localhost:3000", "http://127.0.0.1:3000"}
origins.update(o.strip() for o in os.environ.get("FRONTEND_ORIGIN", "").split(",") if o.strip())
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Server-Timing"],
)


@app.middleware("http")
async def server_timing(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    response.headers["Server-Timing"] = f"app;dur={(time.perf_counter() - t) * 1000:.1f}"
    return response


app.mount("/figures", StaticFiles(directory=FIGURES_ROOT), name="figures")
app.include_router(documents.router, prefix="/documents", tags=["documents"])
app.include_router(chat.router, prefix="/chat", tags=["chat"])


@app.get("/health")
def health():
    from generation.llm import active_provider

    return {"status": "ok", "models_warm": _warm, "llm": active_provider(), **demo.info()}


# Serve the static frontend build last, so API routes take precedence.
if os.path.isdir(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
