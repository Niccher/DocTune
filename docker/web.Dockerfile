# ==============================================================================
# DocTune Studio — Web Service Dockerfile
# ==============================================================================
FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=80 \
    DOCTUNE_ROOT=/app \
    DOCTUNE_DATA_DIR=/app/var

WORKDIR /app

# Install lightweight runtime utilities for healthcheck & network diagnostics
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to prevent installing 5GB+ of unused CUDA wheels,
# then install the doctune-studio package with web extras
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir ".[web]"

# Copy Alembic configuration (migrations are bundled inside src/doctune/db/migrations/)
COPY alembic.ini .

# Create unified runtime state directory tree
RUN mkdir -p /app/var/config /app/var/db /app/var/raw_documents /app/var/datasets \
             /app/var/vectorstore /app/var/runs /app/var/outputs /app/var/storage /app/var/scratch

EXPOSE 80

HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:80/health || exit 1

CMD ["doctune-web", "--host", "0.0.0.0", "--port", "80"]
