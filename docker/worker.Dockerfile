# ==============================================================================
# DocTune Studio — Distributed Celery ML Worker Dockerfile
# ==============================================================================
# Supports both NVIDIA CUDA GPUs (on GCP / GPU hosts) and CPU fallback mode.
# ==============================================================================
ARG TARGET_DEVICE=auto

FROM python:3.12-slim-bookworm AS base

ARG TARGET_DEVICE

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DOCTUNE_ROOT=/app \
    DOCTUNE_DATA_DIR=/app/var \
    HF_HOME=/home/appuser/.cache/huggingface \
    TARGET_DEVICE=${TARGET_DEVICE:-auto}

WORKDIR /app

# Install system dependencies for Hugging Face tokenizers, PyPDF, and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user (matching web container UID/GID for shared volumes)
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash appuser

# Install ML stack and doctune-studio worker package with BuildKit pip caching.
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip setuptools wheel && \
    if [ "$TARGET_DEVICE" = "cpu" ]; then \
        echo "===> [BUILD] Configuring CPU-optimized ML stack (no CUDA/Triton bloat)..." && \
        pip install torch --index-url https://download.pytorch.org/whl/cpu && \
        pip install ".[worker]"; \
    else \
        echo "===> [BUILD] Configuring GPU-accelerated ML stack (CUDA/Triton enabled)..." && \
        pip install ".[worker]"; \
    fi

# Copy Alembic configuration (migrations are bundled inside src/doctune/db/migrations/)
COPY alembic.ini .

# Create unified runtime state directory tree and hand ownership to non-root user
RUN mkdir -p /app/var/config /app/var/db /app/var/raw_documents /app/var/datasets \
             /app/var/vectorstore /app/var/runs /app/var/outputs /app/var/storage \
             /app/var/scratch /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /app /app/var /home/appuser/.cache

USER appuser

CMD ["celery", "-A", "doctune.worker.celery_app:app", "worker", "--loglevel=INFO", "-c", "1", "-Q", "training_queue,data_prep_queue"]
