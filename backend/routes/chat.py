"""Question answering (streaming + non-streaming) and chat-thread CRUD.

POST /chat/ask/stream returns Server-Sent Events:
    event: status   {"stage": "retrieving" | "generating"}
    event: sources  {sources, figure_urls, routed_docs, standalone_query, timings}
    event: token    {"t": "..."}                       (many)
    event: done     {answer, provider, guarded, timings}
    event: error    {"message": "..."}

Sources arrive before the first token, so the UI can show what was
retrieved while the answer is still being written.
"""
from __future__ import annotations

import datetime
import json
import os
import time
import uuid
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend import database
from backend.demo import charge, require_owner, visitor_id
from backend.config import FIGURES_ROOT
from backend.schemas import AskRequest, AskResponse, Source
from backend.session_store import get_session, remove_session
from generation.answer import NOT_FOUND_MESSAGE, build_sources, condense_query, stream_answer
from retrieval.pipeline import retrieve

router = APIRouter()


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------
@router.get("/threads")
def get_threads(owner: str = Depends(visitor_id)):
    return database.list_threads(owner)


@router.post("/threads")
def create_new_thread(request: Request, title: str = "New Chat", owner: str = Depends(visitor_id)):
    charge(request, owner, "chat")
    return database.create_thread(str(uuid.uuid4()), title[:120], owner)


@router.put("/threads/{thread_id}")
def rename_thread(thread_id: str, title: str, owner: str = Depends(visitor_id)):
    require_owner(thread_id, owner)
    database.update_thread_title(thread_id, title.strip()[:120] or "Untitled")
    return {"id": thread_id, "title": title}


@router.get("/threads/{thread_id}/messages")
def get_messages(thread_id: str, owner: str = Depends(visitor_id)):
    require_owner(thread_id, owner)
    return database.get_thread_messages(thread_id)


@router.get("/threads/{thread_id}/docs")
def get_thread_documents(thread_id: str, owner: str = Depends(visitor_id)):
    require_owner(thread_id, owner)
    return database.get_thread_docs(thread_id)


@router.delete("/threads/{thread_id}")
def delete_thread(thread_id: str, owner: str = Depends(visitor_id)):
    require_owner(thread_id, owner)
    database.delete_thread(thread_id)
    remove_session(thread_id)  # also drop that workspace's indices and figures
    return {"deleted": thread_id}


# ---------------------------------------------------------------------------
# Ask
# ---------------------------------------------------------------------------
def _figure_url(path: str) -> str:
    return "/figures/" + os.path.relpath(path, FIGURES_ROOT).replace(os.sep, "/")


def _serialize_sources(sources: list[dict]) -> list[dict]:
    out = []
    for s in sources:
        is_text = s["modality"] == "text"
        out.append(Source(
            id=s["source_id"],
            doc_name=s.get("doc_name", "?"),
            page_number=s.get("page_number"),
            modality=s["modality"],
            text=s.get("text") if is_text else (s.get("caption_text") or None),
            caption=None if is_text else (s.get("caption") or None),
            figure_url=None if is_text else _figure_url(s["image_path"]),
            relevance=round(min(1.0, float(s.get("match", 0.0) if is_text else s.get("score", 0.0))), 4),
            dense_rank=s.get("dense_rank"),
            bm25_rank=s.get("bm25_rank"),
        ).model_dump())
    return out


def _validate(req: AskRequest, request: Request, owner: str) -> dict:
    require_owner(req.session_id, owner)
    documents = get_session(req.session_id)
    if not documents:
        raise HTTPException(400, "No documents uploaded in this chat yet.")
    if not req.selected_docs:
        raise HTTPException(400, "Select at least one document to search.")
    missing = [d for d in req.selected_docs if d not in documents]
    if missing:
        raise HTTPException(400, f"Not found in this chat: {missing}")
    charge(request, owner, "question")
    return documents


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _run(req: AskRequest, documents: dict) -> Iterator[tuple[str, dict]]:
    """Core pipeline as a stream of (event, payload). Shared by both endpoints."""
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    history = database.get_recent_history(req.session_id, max_messages=4)

    yield "status", {"stage": "retrieving"}
    t = time.perf_counter()
    standalone = condense_query(req.query, history)
    if standalone != req.query:
        timings["rewrite_ms"] = round((time.perf_counter() - t) * 1000, 1)

    result = retrieve(standalone, documents, req.selected_docs)
    timings.update(result.timings)

    sources = [] if result.guarded else build_sources(result.context, result.figures)
    serialized = _serialize_sources(sources)
    figure_urls = [s["figure_url"] for s in serialized if s["figure_url"]]
    yield "sources", {
        "sources": serialized,
        "figure_urls": figure_urls,
        "routed_docs": result.routed_docs,
        "standalone_query": standalone if standalone != req.query else None,
        "timings": dict(timings),
    }

    yield "status", {"stage": "generating"}
    t_gen = time.perf_counter()
    provider, tokens = stream_answer(req.query, sources, history)
    parts: list[str] = []
    for tok in tokens:
        if not parts:
            timings["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        parts.append(tok)
        yield "token", {"t": tok}
    answer = "".join(parts).strip() or NOT_FOUND_MESSAGE
    timings["generation_ms"] = round((time.perf_counter() - t_gen) * 1000, 1)
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    response = {
        "answer": answer,
        "sources": serialized,
        "figure_urls": figure_urls,
        "guarded": result.guarded,
        "error": None,
        "routed_docs": result.routed_docs,
        "selected_docs": req.selected_docs,
        "standalone_query": standalone if standalone != req.query else None,
        "provider": provider,
        "timings": timings,
    }
    _persist(req, answer, response)
    yield "done", response


def _persist(req: AskRequest, answer: str, response: dict) -> None:
    ts = datetime.datetime.now().strftime("%I:%M %p")
    database.save_message(req.session_id, {
        "id": f"user-{uuid.uuid4().hex[:8]}", "sender": "user", "text": req.query, "timestamp": ts,
    })
    database.save_message(req.session_id, {
        "id": f"ai-{uuid.uuid4().hex[:8]}", "sender": "assistant", "text": answer,
        "timestamp": ts, "response": response,
    })
    database.save_thread_docs(req.session_id, req.selected_docs)


@router.post("/ask/stream")
def ask_stream(req: AskRequest, request: Request, owner: str = Depends(visitor_id)):
    documents = _validate(req, request, owner)

    def events():
        try:
            for event, payload in _run(req, documents):
                yield _sse(event, payload)
        except Exception as e:  # surface failures to the UI instead of a dead stream
            print(f"[ask] stream failed: {e!r}")
            yield _sse("error", {"message": str(e) or e.__class__.__name__})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request, owner: str = Depends(visitor_id)):
    documents = _validate(req, request, owner)
    final = None
    for event, payload in _run(req, documents):
        if event == "done":
            final = payload
    return AskResponse(**final)
