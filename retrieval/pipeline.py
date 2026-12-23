"""Hybrid multimodal retrieval pipeline.

    query
      |-- dense (bge-small, FAISS)  --.
      |-- lexical (BM25)            --+--> RRF fusion --> cross-encoder rerank --> routing --> context
      '-- CLIP text->image (FAISS)  --> caption-aware figure scoring ------------------------> figures

Every selected document is searched with ONE query embedding (the old
code re-embedded the query once per document) and routing is done from
reranker scores instead of a separate LLM call, which removed a full
network round-trip from every multi-document question.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from indexing.embed_images import embed_image_query
from indexing.embed_text import embed_text_query
from retrieval.fuse import rrf
from retrieval.rerank import score_pairs, sigmoid

# Queries that are about the document as a whole rather than a fact.
BROAD_INTENT = re.compile(
    r"\b(summar(y|ise|ize)|overview|tl;?dr|main (points|ideas|takeaways)|key (points|takeaways|findings)"
    r"|what (is|are) (this|these|the) (document|paper|pdf|file)s?( about)?|compare|comparison|differences?"
    r"|each (document|file|paper)|all (the )?(documents|files|papers))\b",
    re.IGNORECASE,
)
VISUAL_INTENT = re.compile(
    r"\b(figure|fig\.?|chart|diagram|graph|plot|image|picture|photo|illustrat\w*|visual\w*|show me|drawing|map|table)\b",
    re.IGNORECASE,
)


@dataclass
class RetrievalConfig:
    use_dense: bool = True
    use_bm25: bool = True
    use_rerank: bool = True
    use_images: bool = True
    text_model: str | None = None   # override the embedding model (eval baselines)
    candidates_per_retriever: int = 20
    rerank_candidates: int = 12     # cross-encoder cost is linear in this (see eval sweep)
    reranker_onnx_file: str | None = None  # None = default (int8 ONNX); "" = PyTorch
    blend_k: int = 10               # RRF constant for cross-encoder rank + hybrid rank
    blend_ce_weight: float = 2.0    # cross-encoder rank counts double (and breaks ties)
    context_top_n: int = 5
    min_context_n: int = 3          # always send at least this many chunks
    min_context_prob: float = 0.02  # when confident, drop chunks below this
    confident_prob: float = 0.5     # a cross-encoder hit this strong = confident
    route_abs_floor: float = 0.02   # a doc with a chunk at least this relevant...
    route_rel_floor: float = 0.10   # ...and within 10% of the best doc is routed
    route_top_docs: int = 2         # plus the docs of the top-2 blended results
    # "Not in the documents" guard: refuse without calling the LLM only when
    # BOTH signals say off-topic. Calibrated on eval/ for bge-small +
    # MiniLM-L6 (0 false refusals). On-topic but unanswerable questions are
    # left to the LLM, which is instructed to say so.
    guard_max_logit: float = -9.5
    guard_max_dense: float = 0.47
    figure_min_score: float = 0.45
    figure_min_clip: float = 0.25   # without visual intent, CLIP must agree
    figure_rel_margin: float = 0.2  # drop figures scoring far below the best one
    max_figures: int = 3


@dataclass
class RetrievalResult:
    context: list[dict]
    figures: list[dict]
    routed_docs: list[str]
    guarded: bool
    broad: bool
    ranked: list[dict] = field(default_factory=list)          # all reranked text candidates
    ranked_figures: list[dict] = field(default_factory=list)  # all scored figures
    timings: dict[str, float] = field(default_factory=dict)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def _text_candidates(query: str, docs: list[tuple[str, dict]], cfg: RetrievalConfig, timings: dict):
    k = cfg.candidates_per_retriever
    dense: list[tuple[tuple[str, int], float]] = []
    lexical: list[tuple[tuple[str, int], float]] = []

    if cfg.use_dense:
        t = time.perf_counter()
        qv = embed_text_query(query, cfg.text_model)  # once, shared by every document
        timings["embed_ms"] = _ms(t)
        t = time.perf_counter()
        for name, d in docs:
            index = d.get("text_index")
            if index is None or index.ntotal == 0:
                continue
            scores, ids = index.search(qv, min(k, index.ntotal))
            dense += [((name, int(i)), float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]
        dense.sort(key=lambda x: x[1], reverse=True)
        timings["dense_ms"] = _ms(t)

    if cfg.use_bm25:
        t = time.perf_counter()
        for name, d in docs:
            bm25 = d.get("bm25")
            if bm25 is None:
                continue
            lexical += [((name, i), s) for i, s in bm25.search(query, k)]
        lexical.sort(key=lambda x: x[1], reverse=True)
        timings["bm25_ms"] = _ms(t)

    dense_rank = {key: r for r, (key, _) in enumerate(dense, 1)}
    lex_rank = {key: r for r, (key, _) in enumerate(lexical, 1)}
    dense_score = dict(dense)
    lex_score = dict(lexical)
    fused = rrf([[k_ for k_, _ in dense[:k]], [k_ for k_, _ in lexical[:k]]])

    ordered = sorted(fused, key=fused.get, reverse=True)[: cfg.rerank_candidates]
    # Each document's opening chunk (title, authors, abstract) is always a
    # candidate: questions like "who wrote this?" rarely match it lexically
    # or semantically, but the cross-encoder recognises it immediately.
    for name, d in docs:
        if d.get("text_meta") and (name, 0) not in fused:
            ordered.append((name, 0))

    docs_map = dict(docs)
    items = []
    for name, idx in ordered:
        meta = dict(docs_map[name]["text_meta"][idx])
        meta.update(
            doc_name=name,
            modality="text",
            dense_score=dense_score.get((name, idx)),
            bm25_score=lex_score.get((name, idx)),
            dense_rank=dense_rank.get((name, idx)),
            bm25_rank=lex_rank.get((name, idx)),
            rrf_score=fused.get((name, idx), 0.0),
        )
        items.append(meta)
    return items


def _score_figures(
    query: str, docs: list[tuple[str, dict]], page_relevance: dict[tuple[str, int], float], timings: dict
) -> list[dict]:
    """CLIP similarity blended with the relevance of the text printed on
    the figure's page. CLIP alone is weak on charts and diagrams; the
    caption and surrounding text say what a figure shows. Page relevance
    comes from the cross-encoder scores already computed for the text
    candidates, so figure scoring costs no extra reranker pass."""
    image_docs = [(n, d) for n, d in docs if d.get("image_index") is not None and d["image_index"].ntotal]
    if not image_docs:
        return []
    t = time.perf_counter()
    cv = embed_image_query(query)
    visual = bool(VISUAL_INTENT.search(query))
    hits = []
    for name, d in image_docs:
        index = d["image_index"]
        scores, ids = index.search(cv, min(5, index.ntotal))
        for s, i in zip(scores[0], ids[0]):
            if i == -1:
                continue
            fig = dict(d["image_meta"][int(i)])
            clip = float(s)
            clip_norm = min(1.0, max(0.0, (clip - 0.18) / 0.14))
            cap_prob = page_relevance.get((name, fig.get("page_number")), 0.0)
            fig.update(
                doc_name=name, modality="image", clip_score=clip, caption_prob=round(cap_prob, 4),
                score=0.5 * clip_norm + 0.5 * cap_prob + (0.15 if visual else 0.0),
            )
            hits.append(fig)
    hits.sort(key=lambda f: f["score"], reverse=True)
    timings["figures_ms"] = _ms(t)
    return hits


def retrieve(
    query: str,
    documents: dict[str, dict],
    selected_docs: list[str],
    cfg: RetrievalConfig | None = None,
) -> RetrievalResult:
    cfg = cfg or RetrievalConfig()
    timings: dict[str, float] = {}
    t_total = time.perf_counter()
    docs = [(n, documents[n]) for n in selected_docs if n in documents]
    broad = bool(BROAD_INTENT.search(query))

    candidates = _text_candidates(query, docs, cfg, timings)

    # ---- rerank + blend ---------------------------------------------
    # The cross-encoder is precise on keyword-style questions but can
    # badly underrate correct passages for conversational paraphrases.
    # Fusing its rank with the hybrid (dense+BM25) rank keeps the best of
    # both (see the ablation in eval/results.md). The cross-encoder rank is
    # weighted 2x, which also avoids exact ties between (1, 3) and (3, 1).
    if cfg.use_rerank and candidates:
        t = time.perf_counter()
        logits = score_pairs(query, [c["text"] for c in candidates], onnx_file=cfg.reranker_onnx_file)
        for c, logit in zip(candidates, logits):
            c["rerank_score"] = logit
            c["relevance"] = sigmoid(logit)
        timings["rerank_ms"] = _ms(t)
        ce_rank = {id(c): r for r, c in enumerate(sorted(candidates, key=lambda c: c["rerank_score"], reverse=True), 1)}
        hy_rank = {id(c): r for r, c in enumerate(sorted(candidates, key=lambda c: c["rrf_score"], reverse=True), 1)}
        for c in candidates:
            c["final_score"] = cfg.blend_ce_weight / (cfg.blend_k + ce_rank[id(c)]) + 1 / (cfg.blend_k + hy_rank[id(c)])
    else:
        top = max((c["rrf_score"] for c in candidates), default=1.0) or 1.0
        for c in candidates:
            c["relevance"] = c["rrf_score"] / top
            c["final_score"] = c["rrf_score"]
    candidates.sort(key=lambda c: (c["final_score"], c.get("rerank_score", 0.0)), reverse=True)
    top_final = candidates[0]["final_score"] if candidates else 1.0
    for c in candidates:
        c["match"] = c["final_score"] / (top_final or 1.0)  # relative, for display

    # ---- routing: keep documents that actually contain evidence ------
    best_per_doc: dict[str, float] = {}
    for c in candidates:
        best_per_doc[c["doc_name"]] = max(best_per_doc.get(c["doc_name"], 0.0), c["relevance"])
    global_best = max(best_per_doc.values(), default=0.0)
    if broad or not cfg.use_rerank:
        routed = [n for n, _ in docs]
    else:
        floor = max(cfg.route_abs_floor, cfg.route_rel_floor * global_best)
        keep = {n for n, p in best_per_doc.items() if p >= floor}
        keep |= {c["doc_name"] for c in candidates[: cfg.route_top_docs]}
        routed = [n for n, _ in docs if n in keep] or [n for n, _ in docs]

    # ---- context selection -------------------------------------------
    pool = [c for c in candidates if c["doc_name"] in routed]
    confident = global_best >= cfg.confident_prob
    context: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(c: dict) -> None:
        key = (c["doc_name"], c["chunk_id"])
        if key not in seen:
            seen.add(key)
            context.append(c)

    if broad:  # whole-document questions: lead with each document's opening
        for c in pool:
            if c.get("chunk_index", -1) == 0 or c["chunk_id"] == "chunk_1":
                add(c)
    for name in routed:  # every routed document contributes its best chunk
        best = next((c for c in pool if c["doc_name"] == name), None)
        if best:
            add(best)
    for c in pool:
        if len(context) >= max(cfg.context_top_n, len(routed)):
            break
        if confident and len(context) >= cfg.min_context_n and c["relevance"] < cfg.min_context_prob:
            break
        add(c)
    context.sort(key=lambda c: c["final_score"], reverse=True)

    # ---- figures -------------------------------------------------------
    ranked_figures: list[dict] = []
    figures: list[dict] = []
    if cfg.use_images:
        page_rel: dict[tuple[str, int], float] = {}
        for c in candidates:
            key = (c["doc_name"], c.get("page_number"))
            page_rel[key] = max(page_rel.get(key, 0.0), c["relevance"] if cfg.use_rerank else 0.0)
        fig_docs = [d for d in docs if d[0] in routed or d[1].get("kind") == "image"]
        ranked_figures = _score_figures(query, fig_docs, page_rel, timings)
        visual = bool(VISUAL_INTENT.search(query))
        top_fig = ranked_figures[0]["score"] if ranked_figures else 0.0
        figures = [
            f for f in ranked_figures
            if f["score"] >= cfg.figure_min_score
            and f["score"] >= top_fig - cfg.figure_rel_margin  # only near-best figures
            and (visual or f["clip_score"] >= cfg.figure_min_clip)
        ][: cfg.max_figures]
        # Uploaded images may have no descriptive text to score. Show them
        # when the user asks about visuals or only selected images.
        only_images = bool(docs) and all(d.get("kind") == "image" for _, d in docs)
        if not figures and (only_images or visual):
            figures = [f for f in ranked_figures if f.get("source") == "upload"][:1]

    best_dense = max((c.get("dense_score") or 0.0 for c in candidates), default=0.0)
    best_logit = max((c.get("rerank_score", -99.0) for c in candidates), default=-99.0)
    guarded = (
        cfg.use_rerank
        and cfg.use_dense
        and not broad
        and not figures
        and best_logit < cfg.guard_max_logit
        and best_dense < cfg.guard_max_dense
    )

    timings["retrieval_ms"] = _ms(t_total)
    return RetrievalResult(
        context=context,
        figures=figures,
        routed_docs=routed,
        guarded=guarded,
        broad=broad,
        ranked=candidates,
        ranked_figures=ranked_figures,
        timings=timings,
    )
