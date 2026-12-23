---
title: Recall - Multimodal RAG
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: Cited answers over PDFs & images, hybrid retrieval + rerank
---

# Recall: multimodal RAG over PDFs and images

Upload PDFs or images, or click **"Try 4 sample documents"**, and ask questions. Answers stream in with numbered citations to the exact passage, page or figure.

**How it works:** hybrid retrieval (bge-small dense + BM25, fused with RRF), an int8 ONNX cross-encoder reranker, score-based document routing, a calibrated "not found" guard, CLIP figure retrieval, and Groq LLMs streaming over SSE. FastAPI backend, Next.js frontend, one container.

**Measured** on a 68-question benchmark: Recall@1 72% → 87% over the original dense retriever; 96.8% answer accuracy; 100% of unanswerable questions declined.

**Demo limits:** chats are private to your browser and deleted after 24 hours; 20 questions a day; files up to 10 MB.
