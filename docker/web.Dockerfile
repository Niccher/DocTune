# ==============================================================================
# DocTune Studio — Web Service Dockerfile
# ==============================================================================
FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    DOCTUNE_ROOT=/app \
    DOCTUNE_DATA_DIR=/app/var \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

# Install lightweight runtime utilities for healthcheck & network diagnostics
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser

# Install CPU-only PyTorch first to prevent installing 5GB+ of unused CUDA wheels,
# then install the doctune-studio package with web extras
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir ".[web]"

# Copy Alembic configuration (migrations are bundled inside src/doctune/db/migrations/)
COPY alembic.ini .

# Create unified runtime state directory tree and hand ownership to non-root user
RUN mkdir -p /app/var/config /app/var/db /app/var/raw_documents /app/var/datasets \
             /app/var/vectorstore /app/var/runs /app/var/outputs /app/var/storage \
             /app/var/scratch /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /app /app/var /home/appuser/.cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["doctune-web", "--host", "0.0.0.0", "--port", "8000"]
