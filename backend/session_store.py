"""Per-session document store with disk persistence.

Layout: <INDICES_ROOT>/<session_id>/<doc_name>/{text.index,image.index,meta.pkl}

Indices are loaded lazily on first access and kept in memory. If the
configured embedding model changed since a document was indexed, its
text vectors are rebuilt from the stored chunks on load, so switching
models never silently mixes incompatible vector spaces.
"""
from __future__ import annotations

import os
import pickle
import shutil
import threading

import faiss

from backend.config import FIGURES_ROOT, INDICES_ROOT
from indexing.bm25 import BM25Index
from indexing.embed_text import TEXT_MODEL_NAME, embed_and_index_text

_lock = threading.RLock()
_sessions: dict[str, dict[str, dict]] = {}

_META_KEYS = ("text_meta", "image_meta", "scanned_warning", "kind", "stats", "embed_model")


def _safe(component: str) -> str:
    """Reject path traversal in session ids / doc names."""
    component = os.path.basename(component.replace("\\", "/"))
    if component in ("", ".", ".."):
        raise ValueError("invalid path component")
    return component


def _doc_dir(session_id: str, doc_name: str) -> str:
    return os.path.join(INDICES_ROOT, _safe(session_id), _safe(doc_name))


def _save_doc(session_id: str, doc_name: str, data: dict) -> None:
    try:
        d = _doc_dir(session_id, doc_name)
        os.makedirs(d, exist_ok=True)
        for key, fname in (("text_index", "text.index"), ("image_index", "image.index")):
            path = os.path.join(d, fname)
            if data.get(key) is not None:
                faiss.write_index(data[key], path)
            elif os.path.exists(path):
                os.remove(path)
        meta = {k: data.get(k) for k in _META_KEYS}
        meta["bm25"] = data.get("bm25")
        with open(os.path.join(d, "meta.pkl"), "wb") as f:
            pickle.dump(meta, f)
    except Exception as e:
        print(f"[store] failed to persist {doc_name}: {e}")


def _load_doc(session_id: str, doc_name: str) -> dict | None:
    d = _doc_dir(session_id, doc_name)
    meta_path = os.path.join(d, "meta.pkl")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    def read(name):
        p = os.path.join(d, name)
        return faiss.read_index(p) if os.path.exists(p) else None

    data = {
        "text_index": read("text.index"),
        "image_index": read("image.index"),
        "text_meta": meta.get("text_meta") or [],
        "image_meta": meta.get("image_meta") or [],
        "scanned_warning": meta.get("scanned_warning", False),
        "kind": meta.get("kind") or ("pdf" if doc_name.lower().endswith(".pdf") else "image"),
        "stats": meta.get("stats") or {},
        "embed_model": meta.get("embed_model"),
        "bm25": meta.get("bm25"),
    }

    dirty = False
    if data["text_meta"] and data["embed_model"] != TEXT_MODEL_NAME:
        print(f"[store] re-embedding {doc_name} with {TEXT_MODEL_NAME}")
        data["text_index"], _ = embed_and_index_text(data["text_meta"])
        data["embed_model"] = TEXT_MODEL_NAME
        dirty = True
    if data["text_meta"] and not isinstance(data["bm25"], BM25Index):
        data["bm25"] = BM25Index([c["text"] for c in data["text_meta"]])
        dirty = True
    if dirty:
        _save_doc(session_id, doc_name, data)
    return data


def get_session(session_id: str) -> dict[str, dict]:
    with _lock:
        if session_id not in _sessions:
            docs: dict[str, dict] = {}
            sdir = os.path.join(INDICES_ROOT, _safe(session_id))
            if os.path.isdir(sdir):
                for name in sorted(os.listdir(sdir)):
                    try:
                        loaded = _load_doc(session_id, name)
                        if loaded:
                            docs[name] = loaded
                    except Exception as e:
                        print(f"[store] could not load {name}: {e}")
            _sessions[session_id] = docs
        return _sessions[session_id]


def add_document(session_id: str, doc_name: str, data: dict) -> None:
    data.setdefault("embed_model", TEXT_MODEL_NAME)
    with _lock:
        get_session(session_id)[doc_name] = data
        _save_doc(session_id, doc_name, data)


def remove_document(session_id: str, doc_name: str) -> bool:
    with _lock:
        existed = get_session(session_id).pop(doc_name, None) is not None
        shutil.rmtree(_doc_dir(session_id, doc_name), ignore_errors=True)
        shutil.rmtree(os.path.join(FIGURES_ROOT, _safe(session_id), _safe(doc_name)), ignore_errors=True)
        return existed


def remove_session(session_id: str) -> None:
    with _lock:
        _sessions.pop(session_id, None)
        shutil.rmtree(os.path.join(INDICES_ROOT, _safe(session_id)), ignore_errors=True)
        shutil.rmtree(os.path.join(FIGURES_ROOT, _safe(session_id)), ignore_errors=True)


def list_documents(session_id: str) -> list[dict]:
    return [
        {
            "doc_name": name,
            "scanned_warning": data.get("scanned_warning", False),
            "kind": data.get("kind", "pdf"),
            "pages": data.get("stats", {}).get("pages"),
            "chunk_count": len(data.get("text_meta") or []),
            "figure_count": len(data.get("image_meta") or []),
        }
        for name, data in get_session(session_id).items()
    ]
