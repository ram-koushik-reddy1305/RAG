"""Public-demo mode (DEMO_MODE=1): per-visitor privacy, usage limits and
automatic cleanup. Off by default, so local use is unchanged.

Visitors have no accounts. The browser generates a random id, keeps it in
localStorage and sends it as the X-Visitor-Id header; every chat is owned
by the id that created it, and other visitors get a 404 for it.

Limits protect the shared LLM quota (Groq's free tier allows ~100 answers a
day) and the server's disk; they are counted per visitor AND per client IP,
so clearing localStorage does not reset them.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import defaultdict
from datetime import date

from fastapi import Header, HTTPException, Request

DEMO_MODE = os.environ.get("DEMO_MODE", "0") == "1"
QUESTIONS_PER_DAY = int(os.environ.get("DEMO_QUESTIONS_PER_DAY", "20"))
UPLOADS_PER_DAY = int(os.environ.get("DEMO_UPLOADS_PER_DAY", "15"))
CHATS_PER_DAY = int(os.environ.get("DEMO_CHATS_PER_DAY", "20"))
MAX_DOCS_PER_CHAT = int(os.environ.get("DEMO_MAX_DOCS_PER_CHAT", "6"))
RETENTION_HOURS = float(os.environ.get("DEMO_RETENTION_HOURS", "24"))

_VISITOR_ID = re.compile(r"^[A-Za-z0-9-]{16,64}$")
_counts: dict[tuple[str, str, str], int] = defaultdict(int)  # (day, kind, who) -> n
_lock = threading.Lock()


def visitor_id(x_visitor_id: str | None = Header(default=None)) -> str:
    """FastAPI dependency: the chat owner for this request."""
    if not DEMO_MODE:
        return "local"
    if not x_visitor_id or not _VISITOR_ID.match(x_visitor_id):
        raise HTTPException(400, "Missing visitor id. Reload the page.")
    return x_visitor_id


def require_owner(thread_id: str, owner: str) -> None:
    from backend import database

    if database.thread_owner(thread_id) != owner:
        raise HTTPException(404, "Chat not found.")


def _client_ip(request: Request) -> str:
    # Behind the Hugging Face proxy the client is the first X-Forwarded-For hop.
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def charge(request: Request, owner: str, kind: str, amount: int = 1) -> None:
    """Count usage; raise 429 once the visitor or their IP is over the limit."""
    if not DEMO_MODE:
        return
    limit = {"question": QUESTIONS_PER_DAY, "upload": UPLOADS_PER_DAY, "chat": CHATS_PER_DAY}[kind]
    day = date.today().isoformat()
    keys = [(day, kind, "v:" + owner), (day, kind, "ip:" + _client_ip(request))]
    with _lock:
        if any(_counts[k] + amount > limit for k in keys):
            noun = {"question": "questions", "upload": "uploads", "chat": "new chats"}[kind]
            raise HTTPException(
                429, f"Demo limit reached: {limit} {noun} per day. Run it locally for unlimited use (see the README).")
        for k in keys:
            _counts[k] += amount
        for k in [k for k in _counts if k[0] != day]:  # forget previous days
            del _counts[k]


def check_doc_count(current: int, adding: int) -> None:
    if DEMO_MODE and current + adding > MAX_DOCS_PER_CHAT:
        raise HTTPException(400, f"The demo allows up to {MAX_DOCS_PER_CHAT} documents per chat.")


def _cleanup_loop() -> None:
    from backend import database
    from backend.session_store import remove_session

    while True:
        try:
            for thread_id in database.threads_idle_for(RETENTION_HOURS):
                database.delete_thread(thread_id)
                remove_session(thread_id)
        except Exception as e:  # never let cleanup take the server down
            print(f"[demo] cleanup failed: {e!r}")
        time.sleep(15 * 60)


def start_cleanup() -> None:
    if DEMO_MODE:
        threading.Thread(target=_cleanup_loop, daemon=True, name="demo-cleanup").start()


def info() -> dict:
    return {
        "demo": DEMO_MODE,
        "questions_per_day": QUESTIONS_PER_DAY if DEMO_MODE else None,
        "retention_hours": RETENTION_HOURS if DEMO_MODE else None,
        "max_upload_mb": int(os.environ.get("MAX_UPLOAD_MB", "50")),
    }
