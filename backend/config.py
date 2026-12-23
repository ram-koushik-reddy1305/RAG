"""Filesystem locations shared by the backend modules.

Everything lives under RAG_DATA_DIR (default: the backend/ folder, so
existing installs keep their data). Docker sets it to a mounted volume.
"""
from __future__ import annotations

import os

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("RAG_DATA_DIR", BACKEND_DIR)
INDICES_ROOT = os.path.join(DATA_DIR, "_indices")
FIGURES_ROOT = os.path.join(DATA_DIR, "_figures")
DB_PATH = os.path.join(DATA_DIR, "rag_history.db")

for _d in (DATA_DIR, INDICES_ROOT, FIGURES_ROOT):
    os.makedirs(_d, exist_ok=True)

REPO_ROOT = os.path.dirname(BACKEND_DIR)
# One-click sample documents (the evaluation benchmark PDFs).
SAMPLES_DIR = os.environ.get("SAMPLES_DIR", os.path.join(REPO_ROOT, "eval", "fixtures", "benchmark"))
# Static frontend build (`STATIC_EXPORT=1 npm run build` writes frontend/out). When it
# exists the backend serves the UI too, so one container hosts the whole app.
STATIC_DIR = os.environ.get("STATIC_DIR", os.path.join(REPO_ROOT, "frontend", "out"))
