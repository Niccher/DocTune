# DocTune Studio

> **Status: Work in Progress (WIP)** — DocTune Studio is an open-source **hobby & passion project** architected to **scale from a single laptop to multi-GPU servers and large document corpora**. Fellow coders, ML tinkerers, and contributors are warmly welcome to help build, test, and improve it! See [CONTRIBUTING.md](CONTRIBUTING.md) to jump in.

DocTune Studio is a private document fine-tuning and retrieval platform for training 8B-class open-source LLMs (Llama 3, Mistral, Qwen) on your own documents using 4-bit QLoRA, 16-bit LoRA, DPO, and Full Fine-Tuning. It includes an in-process, zero-container hybrid RAG engine (Dense embeddings + BM25) and one-click GGUF/Ollama model export.

**If you only need to run the system, this page is enough.**  
Software engineers & contributors: see [docs/README.md](docs/README.md).

## Tech Stack & What It Does

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Web Studio & API** | Python 3.12, FastAPI, AdminLTE v4, Jinja2 | Dashboard UI, `/api/v1/*` REST API, OpenAI-compatible `/v1/chat/completions`, WebSocket telemetry |
| **ML & Data Pipeline** | PyTorch, Transformers, PEFT, TRL, bitsandbytes, Celery | Async document ingestion, synthetic Q&A prep, QLoRA/LoRA/FFT/DPO training, GGUF export |
| **Database & Queue** | PostgreSQL 16 (SQLite fallback), SQLAlchemy, Alembic, Redis 7 | Multi-tenant runs, metrics, jobs, auth sessions, Celery task broker & real-time Pub/Sub |
| **Storage & Hybrid RAG** | MinIO (S3-compatible), Embedded ChromaDB (`./var/vectorstore`) | Versioned raw docs, datasets, adapter checkpoints, and local dense + BM25 retrieval |
| **Inference (Optional)** | `llama.cpp` server / Ollama (host or Docker profile) | Local zero-cost synthetic Q&A teacher and fine-tuned GGUF model serving |

## How the Containers Interact

- **`doctune-web` (`:80` → `:8000`)**: Serves the UI, REST/OpenAI APIs, WebSocket loss streams, and in-process ChromaDB RAG. Writes run/job metadata to **PostgreSQL**, enqueues heavy jobs onto **Redis**, and streams live metrics back to the browser via Redis Pub/Sub.
- **`doctune-celery-worker`**: Consumes `training_queue` and `data_prep_queue` tasks from **Redis**, runs PyTorch/PEFT training or ingestion, publishes live step metrics to **Redis**, records status in **PostgreSQL**, and uploads checkpoints to **MinIO S3**.
- **`doctune-celery-beat`**: Runs periodic housekeeping and orphan-job reconciliation via **Redis** and **PostgreSQL**.
- **`doctune-postgres` (`127.0.0.1:5432`)**, **`doctune-redis` (`127.0.0.1:6379`)**, **`doctune-minio` (`127.0.0.1:9000/:9001`)**: Core stateful backbone on the isolated `doctune-net` bridge network (all password-authenticated).
- **Optional Profiles**: `doctune-dozzle` (`--profile monitoring`, `:8888`) for live container logs, plus `doctune-ollama` (`--profile ollama`, `:11434`) and `doctune-llama-server` (`--profile inference`, `:8080`).

## What “Running” Looks Like

| Component | URL / Endpoint | Purpose |
| :--- | :--- | :--- |
| **Web Studio UI** | `http://localhost` | Pipeline dashboard, live loss curves, RAG & model playground |
| **FastAPI Swagger** | `http://localhost/api/docs` | Interactive REST API documentation |
| **Health Probe** | `GET http://localhost/health` | Container readiness check (`HTTP 200`) |
| **MinIO S3 Console** | `http://127.0.0.1:9001` | Object storage browser (credentials in `.env`) |
| **Dozzle Logs** | `http://127.0.0.1:8888` | Live container logs (opt-in `--profile monitoring`) |

## Prerequisites

- **Option A — Docker Compose (Recommended)**: Docker Engine 24+ & Compose v2, $\ge 15\text{ GB}$ free disk, optional NVIDIA GPU + Container Toolkit (auto-falls back to CPU).
- **Option B — Native Python**: Python 3.11 or 3.12, Git, `venv`.

## Setup and Run

### 1. One-Click Deployment (Recommended)
```bash
bash scripts/deploy.sh                 # Core stack (Web, Worker, Beat, DB, Redis, MinIO, RAG)
bash scripts/deploy.sh --with-llamacpp # Core stack + local llama.cpp server (Port 8080)
bash scripts/deploy.sh --with-ollama   # Core stack + local Ollama daemon (Port 11434)
```
Manage host inference runners directly: `bash scripts/deploy.sh llamacpp [start|stop|status|logs]` or `bash scripts/deploy.sh ollama [start|stop|status|logs|pull-model]`.

### 2. Manual Docker Compose
```bash
cp .env.example .env
docker compose up --build -d
docker compose logs -f web
docker compose down
```

### 3. Native Python (Without Docker)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[web]"   # Add ",worker" for local PyTorch training
cp .env.example .env
doctune-web               # Starts on port 80 (falls back to 8080 if unprivileged)
```

## Configuration Users May Change

| Variable | Service | Default | Description |
| :--- | :--- | :--- | :--- |
| `WEB_PORT` | `web` | `80` | Web Studio host port |
| `HF_TOKEN` | `celery_worker` | *(empty)* | Hugging Face token for gated models (e.g. Llama 3) |
| `MAX_CPU_THREADS` | `celery_worker` | `7` | CPU thread ceiling (leaving headroom for the OS) |
| `MAX_RAM_GB` | `celery_worker` | `13` | RAM allocation budget ceiling in GB |
| `MINIO_PORT` / `MINIO_CONSOLE_PORT` | `minio` | `9000` / `9001` | S3 API and MinIO console ports |

Full environment reference: [docs/user/configuration.md](docs/user/configuration.md).

## Something Went Wrong?

- **Port 80 or 5432 in use**: Update `WEB_PORT` or `POSTGRES_PORT` in `.env` and re-run `bash scripts/deploy.sh`.
- **Low disk space**: Requires $\ge 15\text{ GB}$ free for checkpoints; run `docker system prune -af` to reclaim space.
- **Out of Memory during training**: Lower `per_device_train_batch_size` to `1` or `2` and use `QLoRA (4-bit)`.
- Full guide: [docs/user/troubleshooting.md](docs/user/troubleshooting.md).

## Repository Standards, Contributing & License

We follow a two-branch Git workflow: all new features and fixes are staged on **`dev`**, then merged into **`main`** via Merge/Pull Request.

- **Want to help?** Check [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — bug reports, docs, UI polish, and ML pipeline PRs are all welcome!
- **Security & History**: [SECURITY.md](SECURITY.md) • [CHANGELOG.md](CHANGELOG.md) • [AUTHORS.md](AUTHORS.md) • [CITATION.cff](CITATION.cff)
- **License**: Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).

## Software Engineers

- **Architecture & C4 Diagrams**: [docs/architecture/overview.md](docs/architecture/overview.md)
- **Inter-Service Communication**: [docs/architecture/communication.md](docs/architecture/communication.md)
- **Local & GCP Deployment**: [docs/architecture/deployment.md](docs/architecture/deployment.md)
- **Making Changes & Task Matrix**: [docs/engineering/making-changes.md](docs/engineering/making-changes.md)
