"""Retrieval benchmark + ablation. Writes eval/results.md.

    python -m eval.generate_benchmark   # once: builds PDFs + questions.jsonl
    python -m eval.run_eval

All four benchmark PDFs are selected for every question (multi-document
setting, one of them a pure distractor), exactly as the app would run.

Configurations
  baseline      MiniLM-L6 dense only      (the project's original retriever)
  dense         bge-small dense only
  bm25          BM25 only
  hybrid        bge-small + BM25, RRF
  full          hybrid + cross-encoder rerank (int8 ONNX) + routing   (production)
  full, PyTorch same, reranker in PyTorch fp32 (latency comparison)

Metrics
  Recall@k / MRR@10 over the ranked text candidates. A hit is a chunk
  from the expected document AND page.
  Context recall: the gold chunk is in what the LLM actually receives.
  Figure Hit@1: the expected figure is ranked first among figures.
  Abstention: unanswerable questions are refused without an LLM call.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from indexing.bm25 import BM25Index  # noqa: E402
from indexing.embed_images import embed_and_index_images  # noqa: E402
from indexing.embed_text import TEXT_MODEL_NAME, embed_and_index_text  # noqa: E402
from ingestion.associate import associate_captions  # noqa: E402
from ingestion.extract_figures import extract_figures_from_pdf  # noqa: E402
from ingestion.extract_text import extract_pdf  # noqa: E402
from retrieval.pipeline import RetrievalConfig, retrieve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(HERE, "fixtures", "benchmark")
FIG_OUT = os.path.join(BENCH_DIR, "_extracted")
QUESTIONS_PATH = os.path.join(HERE, "questions.jsonl")
RESULTS_PATH = os.path.join(HERE, "results.md")
BASELINE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CONFIGS: dict[str, RetrievalConfig] = {
    "baseline (MiniLM dense)": RetrievalConfig(use_bm25=False, use_rerank=False, use_images=False, text_model=BASELINE_MODEL),
    "dense (bge-small)": RetrievalConfig(use_bm25=False, use_rerank=False, use_images=False),
    "bm25": RetrievalConfig(use_dense=False, use_rerank=False, use_images=False),
    "hybrid (bge + bm25, RRF)": RetrievalConfig(use_rerank=False, use_images=False),
    "full, PyTorch reranker": RetrievalConfig(reranker_onnx_file=""),
    "full (hybrid + rerank)": RetrievalConfig(),
}


def ingest(model_name: str | None = None, with_images: bool = True) -> tuple[dict[str, dict], dict[str, float]]:
    docs, ingest_ms = {}, {}
    for fname in sorted(os.listdir(BENCH_DIR)):
        if not fname.endswith(".pdf"):
            continue
        path = os.path.join(BENCH_DIR, fname)
        t = time.perf_counter()
        chunks, _ = extract_pdf(path)
        figures = associate_captions(chunks, extract_figures_from_pdf(path, os.path.join(FIG_OUT, fname))) if with_images else []
        for it in chunks + figures:
            it["doc_name"] = fname
        text_index, text_meta = embed_and_index_text(chunks, model_name)
        image_index, image_meta = embed_and_index_images(figures)
        docs[fname] = {
            "kind": "pdf", "text_index": text_index, "text_meta": text_meta,
            "bm25": BM25Index([c["text"] for c in text_meta]),
            "image_index": image_index, "image_meta": image_meta,
        }
        ingest_ms[fname] = (time.perf_counter() - t) * 1000
    return docs, ingest_ms


def load_questions() -> list[dict]:
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    for q in qs:
        if q["page"] is not None and not isinstance(q["page"], list):
            q["page"] = [q["page"]]
    return qs


def hit(item: dict, q: dict) -> bool:
    return item.get("doc_name") == q["doc"] and item.get("page_number") in q["page"]


def first_hit_rank(items: list[dict], q: dict) -> int | None:
    for i, it in enumerate(items, 1):
        if hit(it, q):
            return i
    return None


def pct(xs: list[float]) -> str:
    return f"{100 * sum(xs) / len(xs):.1f}" if xs else "-"


def p(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def main() -> None:
    if not os.path.exists(QUESTIONS_PATH):
        sys.exit("Run `python -m eval.generate_benchmark` first.")
    questions = load_questions()
    text_qs = [q for q in questions if q["tag"] in ("keyword", "paraphrase")]
    fig_qs = [q for q in questions if q["tag"] == "figure"]
    neg_qs = [q for q in questions if q["tag"] == "unanswerable"]

    print("Ingesting benchmark corpus...")
    ingest()  # first pass loads models; time the second, warm pass
    docs, ingest_ms = ingest()
    baseline_docs, _ = ingest(BASELINE_MODEL)
    all_names = sorted(docs)
    n_chunks = sum(len(d["text_meta"]) for d in docs.values())
    n_figs = sum(len(d["image_meta"]) for d in docs.values())
    import fitz

    n_pages = 0
    for f in all_names:
        with fitz.open(os.path.join(BENCH_DIR, f)) as d:
            n_pages += len(d)

    # Warm every model so latency numbers are steady-state.
    for cfg in CONFIGS.values():
        retrieve("warm up", baseline_docs if cfg.text_model else docs, all_names, cfg)

    rows, by_tag, latency = {}, {}, {}
    full_results = {}
    for name, cfg in CONFIGS.items():
        corpus = baseline_docs if cfg.text_model else docs
        ranks, lat = [], []
        tag_hits: dict[str, list[float]] = {}
        for q in text_qs:
            t = time.perf_counter()
            res = retrieve(q["question"], corpus, all_names, cfg)
            lat.append((time.perf_counter() - t) * 1000)
            r = first_hit_rank(res.ranked, q)
            ranks.append(r)
            tag_hits.setdefault(q["tag"], []).append(1.0 if r == 1 else 0.0)
            if name.startswith("full"):
                full_results[q["question"]] = res
        rows[name] = {
            "R@1": [1.0 if r == 1 else 0.0 for r in ranks],
            "R@3": [1.0 if r and r <= 3 else 0.0 for r in ranks],
            "R@5": [1.0 if r and r <= 5 else 0.0 for r in ranks],
            "MRR": [1.0 / r if r and r <= 10 else 0.0 for r in ranks],
        }
        by_tag[name] = tag_hits
        latency[name] = lat
        print(f"  {name:28s} R@1={pct(rows[name]['R@1'])}  MRR={sum(rows[name]['MRR'])/len(ranks):.3f}")

    # ---- full-pipeline behaviour ------------------------------------
    full = CONFIGS["full (hybrid + rerank)"]
    ctx_recall, routed_ok, routed_n, ctx_sizes, false_guard = [], [], [], [], []
    for q in text_qs:
        res = full_results[q["question"]]
        ctx_recall.append(1.0 if any(hit(c, q) for c in res.context) else 0.0)
        routed_ok.append(1.0 if q["doc"] in res.routed_docs else 0.0)
        routed_n.append(len(res.routed_docs))
        ctx_sizes.append(len(res.context))
        false_guard.append(1.0 if res.guarded else 0.0)

    fig_clip, fig_ours, fig_shown = [], [], []
    for q in fig_qs:
        res = retrieve(q["question"], docs, all_names, full)
        by_clip = sorted(res.ranked_figures, key=lambda f: f["clip_score"], reverse=True)
        fig_clip.append(1.0 if by_clip and hit(by_clip[0], q) else 0.0)
        fig_ours.append(1.0 if res.ranked_figures and hit(res.ranked_figures[0], q) else 0.0)
        fig_shown.append(1.0 if any(hit(f, q) for f in res.figures) else 0.0)
    spurious = [1.0 if full_results[q["question"]].figures else 0.0 for q in text_qs]

    abstained = []
    for q in neg_qs:
        res = retrieve(q["question"], docs, all_names, full)
        abstained.append(1.0 if res.guarded else 0.0)

    # ---- ingestion speed: old extractor (pdfplumber) vs PyMuPDF -------
    extract_cmp = None
    try:
        import pdfplumber
        import fitz

        t_plumb = t_fitz = 0.0
        for f in all_names:
            path = os.path.join(BENCH_DIR, f)
            for _ in range(3):
                t = time.perf_counter()
                with pdfplumber.open(path) as pdf:  # old code opened the file twice
                    [pg.extract_text() for pg in pdf.pages]
                with pdfplumber.open(path) as pdf:
                    [pg.extract_text() for pg in pdf.pages]
                t_plumb += time.perf_counter() - t
                t = time.perf_counter()
                with fitz.open(path) as d:
                    [pg.get_text("text") for pg in d]
                t_fitz += time.perf_counter() - t
        extract_cmp = (t_plumb / 3 * 1000, t_fitz / 3 * 1000)
    except ImportError:
        pass

    # ---- report --------------------------------------------------------
    L = ["# Retrieval benchmark results", ""]
    L.append(
        f"Corpus: {len(all_names)} PDFs, {n_pages} pages, {n_chunks} text chunks, {n_figs} figures "
        f"(one PDF is a same-topic distractor). All 4 documents are selected for every question. "
        f"Embedding model: `{TEXT_MODEL_NAME}`. CPU only."
    )
    L.append(
        f"Questions: {len(text_qs)} text ({sum(q['tag']=='keyword' for q in text_qs)} keyword, "
        f"{sum(q['tag']=='paraphrase' for q in text_qs)} paraphrase), {len(fig_qs)} figure, {len(neg_qs)} unanswerable."
    )
    L += ["", "## Text retrieval (ablation)", ""]
    L.append("| Config | Recall@1 | Recall@3 | Recall@5 | MRR@10 | Keyword R@1 | Paraphrase R@1 | p50 ms | p95 ms |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name in CONFIGS:
        r = rows[name]
        L.append(
            f"| {name} | {pct(r['R@1'])}% | {pct(r['R@3'])}% | {pct(r['R@5'])}% | "
            f"{sum(r['MRR'])/len(r['MRR']):.3f} | {pct(by_tag[name]['keyword'])}% | "
            f"{pct(by_tag[name]['paraphrase'])}% | {statistics.median(latency[name]):.0f} | {p(latency[name], 0.95):.0f} |"
        )
    L += ["", "## Full pipeline behaviour", ""]
    L.append("| Metric | Value |")
    L.append("|---|---|")
    L.append(f"| Context recall (gold passage reaches the LLM) | {pct(ctx_recall)}% |")
    L.append(f"| Routing recall (correct document kept) | {pct(routed_ok)}% |")
    L.append(f"| Avg documents routed (of 4 selected) | {sum(routed_n)/len(routed_n):.2f} |")
    L.append(f"| Avg passages sent to the LLM | {sum(ctx_sizes)/len(ctx_sizes):.2f} |")
    L.append(f"| Unanswerable questions refused (no LLM call) | {pct(abstained)}% |")
    L.append(f"| Answerable questions wrongly refused | {pct(false_guard)}% |")
    L += ["", "## Figure retrieval", ""]
    L.append("| Metric | CLIP only | Caption-aware (ours) |")
    L.append("|---|---|---|")
    L.append(f"| Figure Hit@1 | {pct(fig_clip)}% | {pct(fig_ours)}% |")
    L.append(f"| Correct figure displayed | - | {pct(fig_shown)}% |")
    L.append(f"| Text questions with a figure displayed | - | {pct(spurious)}% |")
    L += ["", "## Ingestion", ""]
    for f, ms in ingest_ms.items():
        L.append(f"- `{f}`: {ms:.0f} ms (extract, chunk, embed, BM25, CLIP)")
    if extract_cmp:
        L.append(
            f"- Text extraction for all 4 PDFs: pdfplumber (old, two passes) {extract_cmp[0]:.0f} ms vs "
            f"PyMuPDF (new, one pass) {extract_cmp[1]:.0f} ms = **{extract_cmp[0]/max(extract_cmp[1],1e-6):.0f}x faster**"
        )
    L.append("")
    text = "\n".join(L)
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("\n" + text)
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
