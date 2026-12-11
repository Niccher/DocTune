# FastAPI Web Studio Service

The `web` service is an asynchronous web server built with **FastAPI** and styled with **AdminLTE v4** (Bootstrap 5), packaged under `src/doctune/`.

---

## 1. Directory Structure

```text
src/doctune/
├── core/                       ← Shared paths (safe_resolve), ULID IDs, HTTP/SSRF & security helpers
├── db/                         ← SQLAlchemy models, session manager & Alembic migrations
│   ├── models.py               ← Project, User, UserSession, ApiKey, Job, Run, MetricPoint, Checkpoint, etc.
│   ├── session.py              ← PostgreSQL/SQLite engine, SessionLocal, init_db
│   └── migrations/             ← Alembic revision scripts
├── pipeline/                   ← Training (QLoRA/LoRA/FFT/DPO), data prep, RAG, eval, GGUF export
├── schemas/                    ← Pydantic job specs & request/response schemas
├── services/                   ← Core business services
│   ├── audit_service.py        ← Immutable state-change audit logging
│   ├── auth_service.py         ← Session cookies, CSRF, API keys, project RBAC
│   ├── config_service.py       ← var/config/settings.json persistence & hardware clamping
│   ├── dataset_version_service.py ← Immutable dataset snapshotting & SHA-256 fingerprinting
│   ├── deployment_service.py   ← Local/container inference deployment orchestration
│   ├── export_service.py       ← LoRA merge, GGUF quantization & Modelfile packaging
│   ├── hf_model_service.py     ← HF Hub search, downloads, caching & private repo push
│   ├── inference_service.py    ← OpenAI-compatible streaming chat completion engine
│   ├── metrics_service.py      ← Training telemetry aggregation
│   ├── process_manager.py      ← Async subprocess lifecycle & log streaming
│   ├── queue_manager.py        ← FIFO training job queue & resumable checkpoints
│   ├── rag_service.py          ← In-process ChromaDB + BM25 RAG orchestration
│   ├── redis_subscriber.py     ← Redis Pub/Sub bridge for live WebSocket streams
│   ├── storage_service.py      ← MinIO / S3 client with local fallback
│   ├── sweep_service.py        ← Hyperparameter grid sweep generator
│   ├── system_service.py       ← Host CPU/RAM/GPU telemetry & safety bounds
│   └── teacher_service.py      ← Universal Teacher LLM adapter & connection diagnostics
├── web/                        ← FastAPI application, routers, templates & static assets
│   ├── routers/                ← admin, auth, dashboard, data_prep, datasets, experiments, inference, landing, models, playground, rag, training
│   ├── static/                 ← Vendor assets, CSS, JS
│   ├── templates/              ← Jinja2 templates (base.html, experiments.html, etc.)
│   ├── cli.py                  ← `doctune-web` CLI entrypoint
│   ├── main.py                 ← FastAPI app factory & middleware
│   └── templates_config.py     ← Centralized Jinja2 global helpers
└── worker/                     ← Celery app (`celery_app.py`) & `doctune-worker` CLI
```

---

## 2. Running Locally (Native Development)

```bash
# Activate virtual environment
source .venv/bin/activate

# Install editable package with web + dev extras (first time)
pip install -e ".[web,dev]"

# Run with auto-reload enabled (default port 80, falls back to 8080 if unprivileged)
doctune-web --reload
```
