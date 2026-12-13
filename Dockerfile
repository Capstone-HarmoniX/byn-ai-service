FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

COPY --from=ghcr.io/astral-sh/uv:0.13.1@sha256:4a1f3666816dafadd20ceb71eac9a7d56d7ef30279f7d64048519ab901ada336 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PORT=8000

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

RUN useradd --create-home --uid 10001 appuser

# Download the local embedding model (Hugging Face) in its own layer so it is
# only fetched again when the pinned model in embeddings.py changes.
ENV HF_HOME=/app/.hf
COPY app/__init__.py ./app/
COPY app/rag/__init__.py app/rag/embeddings.py ./app/rag/
RUN python -c "from app.rag.embeddings import LocalEmbedder; LocalEmbedder().load()"

COPY app ./app
COPY models ./models
COPY knowledge ./knowledge

# Index the BYN documents at build time, so RAG works without an API key or a
# persistent disk. Set RAG_INDEX_PATH empty at runtime to turn RAG off.
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN RAG_EMBEDDING_PROVIDER=local python -m app.rag.ingest --source knowledge/byn --index .rag/byn \
    && chown -R appuser /app/.rag
ENV RAG_EMBEDDING_PROVIDER=local \
    RAG_INDEX_PATH=/app/.rag/byn \
    HF_HUB_OFFLINE=1 APP_ENV=production HF_HUB_DISABLE_TELEMETRY=1
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn app.main:app --no-server-header --no-access-log --host 0.0.0.0 --port ${PORT}"]
