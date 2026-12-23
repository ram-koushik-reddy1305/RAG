"""Dense text embeddings (SentenceTransformers) + FAISS inner-product index.

* Default model: BAAI/bge-small-en-v1.5 (384-d). It outperforms the
  previous all-MiniLM-L6-v2 on retrieval benchmarks at the same size and
  speed. BGE is an *asymmetric* model: queries get an instruction
  prefix, passages don't. Override with TEXT_EMBED_MODEL.
* Query embeddings are LRU-cached: the same question asked again (or
  the same query fanned out to many documents) is embedded once.
"""
from __future__ import annotations

import os
import threading
from functools import lru_cache

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

TEXT_MODEL_NAME = os.environ.get("TEXT_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Instruction prefixes for asymmetric retrieval models.
_QUERY_PREFIXES = {
    "bge": "Represent this sentence for searching relevant passages: ",
    "e5": "query: ",
}
_PASSAGE_PREFIXES = {"e5": "passage: "}

_model_cache: dict[str, SentenceTransformer] = {}
_model_lock = threading.Lock()


def _family(model_name: str) -> str:
    name = model_name.lower()
    if "bge" in name:
        return "bge"
    if "e5" in name:
        return "e5"
    return ""


def get_text_model(model_name: str | None = None) -> SentenceTransformer:
    """Thread-safe cached loader."""
    name = model_name or TEXT_MODEL_NAME
    if name not in _model_cache:
        with _model_lock:
            if name not in _model_cache:
                _model_cache[name] = SentenceTransformer(name, device="cpu")
    return _model_cache[name]


def embed_passages(texts: list[str], model_name: str | None = None) -> np.ndarray:
    name = model_name or TEXT_MODEL_NAME
    prefix = _PASSAGE_PREFIXES.get(_family(name), "")
    vecs = get_text_model(name).encode(
        [prefix + t for t in texts],
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vecs, dtype="float32")


def embed_and_index_text(
    chunks: list[dict], model_name: str | None = None
) -> tuple[faiss.Index | None, list[dict]]:
    """Embed chunk texts and build an IndexFlatIP over L2-normalised
    vectors (inner product == cosine). Returns (None, []) for no chunks."""
    if not chunks:
        return None, []
    vecs = embed_passages([c["text"] for c in chunks], model_name)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index, chunks


@lru_cache(maxsize=1024)
def _cached_query_vec(query: str, model_name: str) -> bytes:
    prefix = _QUERY_PREFIXES.get(_family(model_name), "")
    vec = get_text_model(model_name).encode(
        [prefix + query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vec, dtype="float32").tobytes()


def embed_text_query(query: str, model_name: str | None = None) -> np.ndarray:
    """(1, dim) float32, L2-normalised. Cached per (query, model)."""
    name = model_name or TEXT_MODEL_NAME
    buf = _cached_query_vec(query.strip(), name)
    return np.frombuffer(buf, dtype="float32").reshape(1, -1).copy()
