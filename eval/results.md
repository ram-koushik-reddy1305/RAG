# Retrieval benchmark results

Corpus: 4 PDFs, 20 pages, 20 text chunks, 6 figures (one PDF is a same-topic distractor). All 4 documents are selected for every question. Embedding model: `BAAI/bge-small-en-v1.5`. CPU only.
Questions: 54 text (22 keyword, 32 paraphrase), 8 figure, 6 unanswerable.

## Text retrieval (ablation)

| Config | Recall@1 | Recall@3 | Recall@5 | MRR@10 | Keyword R@1 | Paraphrase R@1 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline (MiniLM dense) | 72.2% | 90.7% | 98.1% | 0.819 | 81.8% | 65.6% | 11 | 14 |
| dense (bge-small) | 72.2% | 96.3% | 100.0% | 0.839 | 81.8% | 65.6% | 15 | 17 |
| bm25 | 68.5% | 79.6% | 87.0% | 0.752 | 100.0% | 46.9% | 0 | 0 |
| hybrid (bge + bm25, RRF) | 77.8% | 88.9% | 96.3% | 0.852 | 100.0% | 62.5% | 0 | 0 |
| full, PyTorch reranker | 87.0% | 96.3% | 98.1% | 0.920 | 100.0% | 78.1% | 192 | 206 |
| full (hybrid + rerank) | 87.0% | 96.3% | 98.1% | 0.920 | 100.0% | 78.1% | 180 | 203 |

## Full pipeline behaviour

| Metric | Value |
|---|---|
| Context recall (gold passage reaches the LLM) | 98.1% |
| Routing recall (correct document kept) | 100.0% |
| Avg documents routed (of 4 selected) | 1.59 |
| Avg passages sent to the LLM | 3.98 |
| Unanswerable questions refused (no LLM call) | 50.0% |
| Answerable questions wrongly refused | 0.0% |

## Figure retrieval

| Metric | CLIP only | Caption-aware (ours) |
|---|---|---|
| Figure Hit@1 | 100.0% | 100.0% |
| Correct figure displayed | - | 100.0% |
| Text questions with a figure displayed | - | 7.4% |

## Ingestion

- `aquaflow_manual.pdf`: 292 ms (extract, chunk, embed, BM25, CLIP)
- `lumen_paper.pdf`: 294 ms (extract, chunk, embed, BM25, CLIP)
- `northwind_policies.pdf`: 88 ms (extract, chunk, embed, BM25, CLIP)
- `orion_handbook.pdf`: 322 ms (extract, chunk, embed, BM25, CLIP)
- Text extraction for all 4 PDFs: pdfplumber (old, two passes) 575 ms vs PyMuPDF (new, one pass) 14 ms = **42x faster**

