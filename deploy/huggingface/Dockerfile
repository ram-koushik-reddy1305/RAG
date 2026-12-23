# Hugging Face Space (Docker SDK): the whole app in one container.
# The Next.js UI is built to static files and served by FastAPI on port 7860.
# Built by scripts/deploy_hf.py, which copies this file to the Space root.

# ---- 1. frontend: static export --------------------------------------------
FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# Empty API base = same origin.
ENV STATIC_EXPORT=1 NEXT_PUBLIC_API_BASE= NEXT_TELEMETRY_DISABLED=1
RUN npm run build && rm -rf out/images

# ---- 2. backend ----------------------------------------------------------------
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# CPU-only torch; the eval-only packages at the end of requirements.txt are skipped.
COPY --chown=user requirements.txt ./
RUN sed '/^# Benchmark/,$d' requirements.txt > requirements-app.txt \
    && pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements-app.txt

COPY --chown=user backend ./backend
COPY --chown=user ingestion ./ingestion
COPY --chown=user indexing ./indexing
COPY --chown=user retrieval ./retrieval
COPY --chown=user generation ./generation
COPY --chown=user samples ./samples
COPY --from=ui --chown=user /ui/out ./static

ENV PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/home/user/.cache/huggingface \
    RAG_DATA_DIR=/tmp/rag_data \
    STATIC_DIR=/home/user/app/static \
    SAMPLES_DIR=/home/user/app/samples \
    DEMO_MODE=1 \
    MAX_UPLOAD_MB=10 \
    MAX_PAGES=40

# Bake model weights into the image so a cold start doesn't download them.
RUN python -c "from indexing.embed_text import get_text_model; get_text_model(); \
from retrieval.rerank import get_reranker; get_reranker(); \
from indexing.embed_images import get_clip_model; get_clip_model()"

EXPOSE 7860
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
