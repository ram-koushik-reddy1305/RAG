"""CLIP image embeddings (open_clip) + FAISS index.

CLIP's image and text towers share one embedding space, so a plain text
query embedded with the TEXT tower can retrieve figures from the IMAGE
index. The model is loaded lazily: documents without figures never pay
the CLIP load cost, and query-side CLIP embedding is skipped entirely
when no selected document has an image index.
"""
from __future__ import annotations

import threading
from functools import lru_cache

import faiss
import numpy as np
import torch
from PIL import Image

CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"
_BATCH = 16

_clip_cache: dict[str, tuple] = {}
_clip_lock = threading.Lock()


def get_clip_model():
    """Cached (model, preprocess, tokenizer)."""
    key = f"{CLIP_MODEL_NAME}::{CLIP_PRETRAINED}"
    if key not in _clip_cache:
        with _clip_lock:
            if key not in _clip_cache:
                import open_clip  # heavy import, deferred

                model, _, preprocess = open_clip.create_model_and_transforms(
                    CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
                )
                tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
                model.eval()
                _clip_cache[key] = (model, preprocess, tokenizer)
    return _clip_cache[key]


def embed_and_index_images(figures: list[dict]) -> tuple[faiss.Index | None, list[dict]]:
    """Embed figures in batches. Returns (None, []) when there are none --
    a normal path for text-only PDFs."""
    if not figures:
        return None, []

    model, preprocess, _ = get_clip_model()
    kept: list[dict] = []
    tensors = []
    for fig in figures:
        try:
            img = Image.open(fig["image_path"]).convert("RGB")
            tensors.append(preprocess(img))
            kept.append(fig)
        except Exception:
            continue  # unreadable extraction -- skip, don't fail the upload
    if not tensors:
        return None, []

    out = []
    with torch.inference_mode():
        for i in range(0, len(tensors), _BATCH):
            batch = torch.stack(tensors[i : i + _BATCH])
            out.append(model.encode_image(batch).float().cpu().numpy())
    vecs = np.ascontiguousarray(np.concatenate(out), dtype="float32")
    faiss.normalize_L2(vecs)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index, kept


@lru_cache(maxsize=1024)
def _cached_clip_query(query: str) -> bytes:
    model, _, tokenizer = get_clip_model()
    with torch.inference_mode():
        vec = model.encode_text(tokenizer([query])).float().cpu().numpy()
    vec = np.ascontiguousarray(vec, dtype="float32")
    faiss.normalize_L2(vec)
    return vec.tobytes()


def embed_image_query(query: str) -> np.ndarray:
    """Embed a text query with CLIP's TEXT tower. Cached."""
    buf = _cached_clip_query(query.strip())
    return np.frombuffer(buf, dtype="float32").reshape(1, -1).copy()
