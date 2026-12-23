"""Cross-encoder reranking, served with ONNX Runtime (int8) when available.

A bi-encoder (embed_text.py) scores query and passage independently, so
it is fast but coarse. A cross-encoder reads (query, passage) jointly
and is far more precise, but too slow to run over a whole corpus -- so
it only rescores the hybrid-retrieval candidates.

Latency: running the cross-encoder through ONNX Runtime with an int8
quantized graph is several times faster on CPU than PyTorch eager mode
(see eval/results.md). If onnxruntime is missing or the ONNX file can't
be fetched, we fall back to the PyTorch sentence-transformers model.

We work with raw logits and apply our own sigmoid, so relevance is an
absolute probability comparable across queries and documents. (The
previous implementation min-max normalised scores per query, which
always maps the best hit to 1.0 -- so its "not found" guard never fired.)
"""
from __future__ import annotations

import math
import os
import threading

import numpy as np

RERANKER_MODEL_NAME = os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# Empty string disables ONNX and forces the PyTorch backend.
RERANKER_ONNX_FILE = os.environ.get("RERANKER_ONNX_FILE", "onnx/model_quint8_avx2.onnx")
MAX_LENGTH = 320

_cache: dict[tuple[str, str], object] = {}
_lock = threading.Lock()


class OnnxCrossEncoder:
    """Minimal ONNX Runtime cross-encoder (tokenizer + one session)."""

    def __init__(self, repo: str, onnx_file: str, max_length: int = MAX_LENGTH):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        path = hf_hub_download(repo, onnx_file)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        self.max_length = max_length
        self.backend = f"onnx:{os.path.basename(onnx_file)}"

    def logits(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            enc = self.tokenizer(
                [q for q, _ in batch], [p for _, p in batch],
                padding=True, truncation="only_second", max_length=self.max_length, return_tensors="np",
            )
            feed = {k: v.astype("int64") for k, v in enc.items() if k in self.input_names}
            res = self.session.run(None, feed)[0]
            out.append(res[:, 0] if res.ndim == 2 else res)
        return np.concatenate(out).astype("float32")


class TorchCrossEncoder:
    def __init__(self, repo: str, max_length: int = MAX_LENGTH):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(repo, device="cpu", max_length=max_length)
        self.backend = "torch"

    def logits(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        import torch

        identity = torch.nn.Identity()
        # The activation kwarg was renamed between sentence-transformers v3 and v4.
        for kwarg in ("activation_fn", "activation_fct"):
            try:
                return np.asarray(
                    self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False, **{kwarg: identity}),
                    dtype="float32",
                )
            except TypeError:
                continue
        return np.asarray(self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False), dtype="float32")


def get_reranker(model: str | None = None, onnx_file: str | None = None):
    model = model or RERANKER_MODEL_NAME
    onnx_file = RERANKER_ONNX_FILE if onnx_file is None else onnx_file
    key = (model, onnx_file)
    if key not in _cache:
        with _lock:
            if key not in _cache:
                reranker = None
                if onnx_file:
                    try:
                        reranker = OnnxCrossEncoder(model, onnx_file)
                    except Exception as e:
                        print(f"[rerank] ONNX backend unavailable ({e}); using PyTorch")
                _cache[key] = reranker or TorchCrossEncoder(model)
    return _cache[key]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def score_pairs(query: str, passages: list[str], model: str | None = None, onnx_file: str | None = None) -> list[float]:
    """Cross-encoder logits for (query, passage) pairs."""
    if not passages:
        return []
    reranker = get_reranker(model, onnx_file)
    return [float(s) for s in reranker.logits([(query, p) for p in passages])]
