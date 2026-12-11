# Architecture Overview

DocTune Studio is a **standalone, single-repository distributed ML platform** (`Niccher/DocTune`). Although started as an open-source hobby project, its architecture decouples web serving from heavy ML execution so it can scale cleanly from a single local workstation to multi-GPU servers and cloud storage.

> **Repository Topology**: All core services (`web`, `celery_worker`, `celery_beat`, `pipeline`, `db`) live inside this single repository under `src/doctune/`. There are no sibling repositories; external integrations are optional host/container inference engines (`llama.cpp`, `Ollama`), Hugging Face Hub, and user-configured cloud Teacher LLM endpoints.

---

## 1. C4 Context & Container Diagram

```mermaid
flowchart TB
    User["Operator / ML Engineer"]
    HF["Hugging Face Hub\n(Base Models & Tokenizers)"]
    Teacher["Universal Teacher LLM Gateway\n(Ollama / llama.cpp / Grok / Gemini / OpenAI)"]

    subgraph Studio["DocTune Studio Platform (doctune-net)"]
        subgraph WebContainer["doctune-web (:80 -> :8000)"]
            WebUI["FastAPI Studio & AdminLTE v4"]
            RAGEngine["In-Process RAG Engine\n(Dense + BM25 RRF Retriever)"]
            ChromaStore[("Embedded ChromaDB\n(./var/vectorstore)")]
            WebUI <--> RAGEngine
            RAGEngine <--> ChromaStore
        end
        Worker["doctune-celery-worker\n(PyTorch / CUDA / PEFT / TRL)"]
        Beat["doctune-celery-beat\n(Scheduler & Orphan Reconciliation)"]
        Storage[("doctune-minio S3\n(127.0.0.1:9000 / :9001)")]
        DB[("doctune-postgres 16\n(127.0.0.1:5432)")]
        Broker[("doctune-redis 7\n(127.0.0.1:6379, Auth)")]
        Dozzle["doctune-dozzle (Opt-In)\n(127.0.0.1:8888)"]
    end

    User -->|HTTP / REST / WebSocket| WebUI
    WebUI -->|Dispatch Training & Prep Tasks| Broker
    Beat -->|Periodic Cleanup & Reconciliation| Broker
    Beat -->|Check Stale Jobs| DB
    Broker -->|Consume Queues| Worker
    Worker -->|Download Base Weights| HF
    Worker -->|Synthetic Q&A Ingestion| Teacher
    Worker -->|Publish Live Step Metrics| Broker
    Broker -.->|Pub/Sub Telemetry| WebUI
    Worker -->|Save Checkpoints & Datasets| Storage
    Worker -->|Update Job / Run Status| DB
    WebUI -->|Read/Write Runs, Auth, Projects| DB
    WebUI -->|Presigned URLs & Uploads| Storage
```

---

## 2. Container Mapping (`docker-compose.yml`)

| Container Name | Base Image / Build | Service Responsibility | Host Port Binding | Persistent Volumes |
| :--- | :--- | :--- | :--- | :--- |
| `doctune-web` | `docker/web.Dockerfile` (`python:3.12-slim-bookworm`) | Serves AdminLTE v4 UI, `/api/v1/*` REST API, `/v1/*` OpenAI API, WebSocket telemetry, in-process ChromaDB RAG | `${WEB_PORT:-80}:8000` | `var_data` (`/app/var`), `artifacts_data` (`/app/var/runs`), `scratch_data`, `hf_cache` |
| `doctune-celery-worker` | `docker/worker.Dockerfile` (`python:3.12-slim-bookworm`) | Executes QLoRA/LoRA/FFT/DPO training, synthetic Q&A data prep, RAG indexing, GGUF export, checkpoint uploads | None (internal) | `var_data`, `artifacts_data`, `scratch_data`, `hf_cache` |
| `doctune-celery-beat` | `doctune-celery-worker` image | Periodic task scheduler & orphan job reconciliation | None (internal) | `var_data` (`/app/var`) |
| `doctune-postgres` | `postgres:16.4-alpine` | Multi-tenant relational store for users, projects, runs, jobs, metrics, checkpoints, audit logs | `127.0.0.1:5432` | `pg_data` |
| `doctune-redis` | `redis:7.4-alpine` | Password-authenticated Celery broker & real-time telemetry Pub/Sub | `127.0.0.1:6379` | `redis_data` |
| `doctune-minio` | `minio/minio:RELEASE.2025-02-18T16-25-55Z` | S3-compatible object storage for raw docs, versioned datasets, and model weights | `127.0.0.1:9000`, `127.0.0.1:9001` | `minio_data` |
| `doctune-dozzle` *(opt-in)* | `amir20/dozzle:v8.10.2` (`--profile monitoring`) | Real-time container log viewer | `127.0.0.1:8888` | `/var/run/docker.sock:ro` |
| `doctune-ollama` *(opt-in)* | `ollama/ollama:0.5.7` (`--profile ollama`) | Optional in-Docker Ollama inference engine | `127.0.0.1:11434` | `ollama_models` |
| `doctune-llama-server` *(opt-in)* | `ghcr.io/ggerganov/llama.cpp:server-b4600` (`--profile inference`) | Optional in-Docker `llama.cpp` GGUF inference server | `127.0.0.1:8080` | `artifacts_data:/models:ro`, `hf_cache` |

> **Local Dev vs. Production Compose**: `docker-compose.override.yml` automatically bind-mounts `./src:/app/src` for local development. For immutable production deployments, run `docker compose -f docker-compose.yml up -d`. For NVIDIA GPU passthrough, layer `-f docker-compose.gpu.yml`.

---

## 3. Trust Boundaries & Security Model

1. **Client to Web Studio (`:80`)**: HTTP/WebSocket traffic with server-side session cookies (CSRF-protected), programmatic Bearer API keys (`dt_live_*`), and project-membership middleware. All hyperparameter and resource inputs are sanitized and clamped via `ConfigService`.
2. **Internal Network (`doctune-net`)**: Private Docker bridge network. PostgreSQL, Redis, and MinIO bind strictly to `127.0.0.1` on the host and require credentials (`POSTGRES_PASSWORD`, `REDIS_PASSWORD`, `MINIO_ROOT_PASSWORD`).
3. **Artifact Isolation**: Model weights are stored in MinIO and served via time-limited **S3 Presigned URLs** rather than raw filesystem exposure.
4. **In-Process Vector Store Isolation**: ChromaDB operates in-process using SQLite/HNSW under `var/vectorstore/`. Collections are strictly partitioned by `project_id` (`doctune_{project_id}`).
5. **Path Traversal & SSRF Hardening**: All filesystem resolution passes through `doctune.core.paths.safe_resolve()`, rejecting `..`, NUL bytes, and symlink escapes; outbound Teacher LLM requests are validated against SSRF rules.
