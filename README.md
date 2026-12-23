# Recall: Multimodal RAG over PDFs and images

Ask questions across PDFs and images and get **streamed, cited answers**. Every claim links to the exact passage, page, or figure it came from.

**Stack:** FastAPI · Next.js 15 / React 19 · FAISS · BM25 · `bge-small-en-v1.5` · MiniLM cross-encoder (int8 ONNX Runtime) · OpenCLIP · SQLite · Groq / Ollama

| | Original version | This version |
|---|---|---|
| Retrieval | dense only (MiniLM) | **hybrid** dense (bge-small) + BM25, RRF, cross-encoder rerank fused with hybrid rank |
| Recall@1 (54-question benchmark) | 72.2% | **87.0%** |
| MRR@10 | 0.819 | **0.920** |
| Context recall (gold passage reaches the LLM) | n/a | **98.1%** |
| "Not found" guard | never fired (normalised score ≥ 1.0) | refuses off-topic questions without an LLM call, **0% false refusals** |
| Multi-doc routing | extra LLM call per question | score-based, **no LLM call**, 100% routing recall |
| Time to first content | full answer after generation | sources stream in after ~0.3 s retrieval, then tokens |
| PDF text extraction | pdfplumber, 2 passes | PyMuPDF, 1 pass, **~40× faster** |
| Follow-up questions | no memory | conversation-aware query rewriting |
| Citations | free-text | numbered `[n]` chips → source inspector |

All numbers come from `eval/results.md`, which `python -m eval.run_eval` regenerates. See [Evaluation](#evaluation).

---

## Architecture

```
                 ┌──────────────────────── Ingestion (per upload) ────────────────────────┐
PDF / image ───► │ PyMuPDF text (1 pass) → sentence-aware chunks (≤180 words, 1-sentence  │
                 │ overlap, page-exact) → bge-small embeddings → FAISS  +  BM25 index     │
                 │ PyMuPDF raster figures → dedupe → caption association → CLIP → FAISS   │
                 │ Uploaded images → (optional) Groq vision description → searchable text │
                 └────────────────────────────────────────────────────────────────────────┘

question ─► follow-up rewrite (only if it depends on history; fast Qwen model)
          ─► dense top-20 ─┐
          ─► BM25 top-20  ─┴► RRF ─► top-12 + each doc's first chunk
                                  ─► cross-encoder (int8 ONNX) ─► RRF(2×CE rank, hybrid rank)
                                  ─► routing: keep docs with real evidence
                                  ─► context: best chunk per routed doc + top-ranked, ≤5
          ─► CLIP text→image ─► score = CLIP ⊕ relevance of the figure's page text
          ─► guard: off-topic (CE logit < −9.5 AND cosine < 0.47) → refuse, no LLM call
          ─► numbered sources → LLM (Groq → Ollama → extractive fallback) ─► SSE stream
```

### Design decisions, and the measurements behind them

- **Hybrid retrieval.** Dense retrieval misses exact tokens (error codes like `E07`, names, grant IDs): keyword Recall@1 is 81.8%. BM25 gets 100% on those but only 46.9% on paraphrases. RRF fusion keeps both strengths.
- **Cross-encoder fused with first-stage rank.** The MS-MARCO cross-encoder is precise on keyword-style queries but sometimes scores correct passages for conversational paraphrases near −11 ("Who gets additional stock options?"). Fusing its rank (2× weight) with the hybrid rank gives the best and most stable result: 87.0% R@1 at every candidate count from 8 to 24. With 1× weight, results depended on tie-breaking.
- **Reranking only 12 candidates.** The sweep showed no quality gain above 12. Reranker cost is linear in candidates, so 12 keeps it at ~140 ms on a laptop CPU.
- **int8 ONNX reranker.** Same ranking quality as PyTorch fp32 and ~21% lower latency (138 vs 175 ms p50, 12 pairs, i7-1360P). It falls back to PyTorch automatically.
- **Calibrated guard.** No single cross-encoder threshold separated answerable from unanswerable questions (AUROC 0.87, overlapping ranges). Requiring both a very low cross-encoder logit and low embedding similarity catches clearly off-topic questions with zero false refusals. Near-topic unanswerables are left to the LLM, which is instructed to say "not found".
- **Routing without an LLM.** The original made a 120B-model call before every multi-document search. Routing now uses reranker evidence plus the top blended hits: 100% routing recall, 1.6 of 4 documents searched on average.
- **Caption-aware figure ranking.** A figure's score blends CLIP similarity with the cross-encoder relevance of the text on its page, which reuses scores already computed (no extra model pass). Without visual intent in the question, CLIP must also agree, which keeps unrelated charts out of text answers.
- **Latency.** One query embedding is shared by all documents (the old code re-embedded per document), with an LRU query cache. Models are warmed at startup, the Groq client is reused, and Ollama reachability is cached (an absent Ollama no longer costs a 5 s timeout). Answers stream over SSE, so sources render before the first token.

---

## Features

- **Streaming answers** with live stages ("Searching 3 documents…" → "Read 5 sources · writing answer…").
- **Inline citations:** hover `[n]` for a preview, click it to open the **source inspector** (relevance bar, semantic/keyword ranks, query-term highlighting, figure preview).
- **Figures in answers:** charts and diagrams retrieved from PDFs are shown next to the text.
- **Per-chat knowledge base:** select which documents to search; drag & drop, paste (Ctrl+V), multi-upload with progress.
- **Conversation memory:** follow-ups like "what about the second one?" are rewritten into standalone queries, and the rewrite is shown.
- **Latency badge** on every answer (retrieval / first token / total, with a per-stage tooltip).
- Dark/light theme, thread search, rename/delete, `Ctrl+K` new chat, `Esc` closes panels.
- **Works without any API key:** extractive answers pick the most relevant sentences and cite them.

---

## Quick start

**Prerequisites:** Python 3.10+ and Node 20+.

```bash
# backend (from the repo root)
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # add a free GROQ_API_KEY for synthesized answers
uvicorn backend.main:app --port 8000

# frontend (second terminal)
cd frontend
npm install
npm run dev                        # http://localhost:3000
```

Or with Docker: `docker compose up --build`.

**LLM options:** Groq (`GROQ_API_KEY`, recommended: free tier; answers with `openai/gpt-oss-120b` at low reasoning effort, rewrites follow-ups and describes uploaded images with `qwen/qwen3.8-27b`, and falls back between the two if one is retired) → local Ollama (`ollama serve`, set `OLLAMA_MODEL`) → extractive mode. Reasoning models' `<think>` blocks are stripped from the stream automatically.

### Deploy (Hugging Face Spaces, free)

The whole app runs in one container: the Next.js UI is built to static files (`STATIC_EXPORT=1`) and FastAPI serves it next to the API.

```bash
hf auth login                      # once, with a write token from huggingface.co/settings/tokens
python scripts/deploy_hf.py        # creates or updates the Space <you>/recall-rag
```

Then add `GROQ_API_KEY` under the Space's *Settings → Variables and secrets*. The deploy script uploads an explicit allowlist of files and refuses to upload anything that looks like an API key.

The Space runs in **demo mode** (`DEMO_MODE=1`): each browser gets an anonymous id and sees only its own chats, chats are deleted after 24 hours, and per-visitor/per-IP daily limits protect the shared LLM quota. A **"Try 4 sample documents"** button loads the benchmark PDFs. Local runs are unaffected.

---

## Evaluation

```bash
python -m eval.generate_benchmark   # builds 4 PDFs (20 pages, 6 raster figures) + 68 labelled questions
python -m eval.run_eval             # ablation + pipeline metrics -> eval/results.md
```

The benchmark is synthetic on purpose. Every fact is unique and its page is known, and no LLM has seen these documents, so it measures retrieval rather than memorisation. It contains an HR handbook, a research paper, a product manual, and a **same-topic distractor** (another company's policies). All 4 documents are selected for every question. Question types: 22 keyword (codes, names, numbers), 32 paraphrase (deliberately different wording), 8 figure, 6 unanswerable.

See [`eval/results.md`](eval/results.md) for the full tables. Latency is measured on a laptop CPU (i7-1360P) and varies with machine load.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents/upload` | multipart `session_id`, `files[]` → per-file stats and ingest time |
| `GET` | `/documents?session_id=` | documents in a chat |
| `DELETE` | `/documents/{name}?session_id=` | remove a document (index and figures) |
| `POST` | `/chat/ask/stream` | **SSE:** `status`, `sources`, `token`…, `done`, `error` |
| `POST` | `/chat/ask` | same pipeline, single JSON response |
| `GET/POST/PUT/DELETE` | `/chat/threads…` | thread CRUD and history |
| `GET` | `/health` | model warm-up state and active LLM provider |

## Repository layout

```
backend/      FastAPI app, SSE chat route, uploads, SQLite, on-disk index store
ingestion/    PyMuPDF text + sentence chunking, figure extraction, caption association
indexing/     bge embeddings + FAISS, BM25, CLIP image index
retrieval/    hybrid pipeline: fusion, ONNX cross-encoder, routing, guard, figure scoring
generation/   prompts with numbered citations, query rewriting, Groq/Ollama streaming, extractive fallback
frontend/     Next.js 15 app: chat, citation chips, source inspector, document bar
eval/         benchmark generator, ablation runner, results.md
```

## Known limitations

- The LLM sees figure *captions and page text*, not pixels. Uploaded standalone images get a vision-model description only when a Groq key is set.
- Vector-drawn diagrams (not embedded rasters) aren't extracted as figures.
- The guard is calibrated for the default embedding and reranker models. Recalibrate it with `eval/` if you change models.
- Synthetic benchmark: it's useful for ablations, but it's small. Absolute numbers on real corpora will differ.

## License

MIT
