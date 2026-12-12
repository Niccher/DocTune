# DocTune Studio

> **Status: Work in Progress (WIP)** — DocTune Studio is an open-source **hobby & passion project** sized out of the box for **family or small private teams (~1–20 users)**, yet architected on Docker, Celery, PostgreSQL, and S3 so it can **scale to larger teams and large document corpora**. Fellow coders and contributors are warmly welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

DocTune Studio is a private document fine-tuning and retrieval platform for training 8B-class open-source LLMs (Llama 3, Mistral, Qwen) on your own documents using 4-bit QLoRA, 16-bit LoRA, DPO, and Full Fine-Tuning, with an in-process hybrid RAG engine (Dense + BM25) and one-click GGUF/Ollama export.

**If you only need to run the system, this page is enough.**  
Software engineers & contributors: see [docs/README.md](docs/README.md).

## Tech Stack & What It Does

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Web Studio & API** | Python 3.12, FastAPI, AdminLTE v4, Jinja2 | Dashboard UI, `/api/v1/*` REST API, OpenAI-compatible `/v1/chat/completions`, WebSocket telemetry |
| **ML & Data Pipeline** | PyTorch, Transformers, PEFT, TRL, bitsandbytes, Celery | Async document ingestion, synthetic Q&A prep, QLoRA/LoRA/FFT/DPO training, GGUF export |
| **Database & Queue** | PostgreSQL 16 (SQLite fallback), SQLAlchemy, Alembic, Redis 7 | Multi-tenant runs, metrics, jobs, auth sessions, Celery task broker & real-time Pub/Sub |
| **Storage & Hybrid RAG** | MinIO (S3-compatible), Embedded ChromaDB (`./var/vectorstore`) | Project-scoped raw docs, datasets, checkpoints, and local dense + BM25 retrieval |
| **Inference (Optional)** | `llama.cpp` / Ollama (local GGUF) or Cloud Frontier APIs | Default `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`Q4_K_M`, ~1.1 GB) or opt-in Gemini/OpenAI/Claude/Grok via API key |

## How the Containers Interact

- **`doctune-web` (`:80` → `:8000`)**: Serves the UI, REST/OpenAI APIs, WebSockets, and in-process ChromaDB RAG; writes metadata to **PostgreSQL**, enqueues jobs onto **Redis**, and streams live metrics via Redis Pub/Sub.
- **`celery_worker` *(horizontally scalable)* & `doctune-celery-beat`**: Workers consume `training_queue`/`data_prep_queue` from **Redis**, run PyTorch/PEFT jobs, publish metrics to **Redis**, and upload artifacts to **MinIO S3**; Beat reconciles stale jobs.
- **`doctune-postgres`, `doctune-redis`, `doctune-minio`**: Password-authenticated stateful services bound to `127.0.0.1` on the private `doctune-net` bridge network.
- **Optional Profiles**: `doctune-dozzle` (`--profile monitoring`, `:8888`), `doctune-ollama` (`--profile ollama`, `:11434`), `doctune-llama-server` (`--profile inference`, `:8080`).

## Prerequisites & Download

- **Docker Compose (Recommended)**: Docker Engine 24+ & Compose v2, $\ge 15\text{ GB}$ free disk, optional NVIDIA GPU.
- **Native Python**: Python 3.11 or 3.12, Git, `venv`.
- **Download**: Use `git clone https://github.com/Niccher/DocTune.git` (recommended for updates & contributing), or download a pinned source `.zip` from **GitHub Releases** (`v1.4.x` tags).

## Setup and Run

### 1. One-Click Deployment & Dynamic Secrets (Recommended)
```bash
bash scripts/deploy.sh                 # Core stack (auto-generates .env secrets)
bash scripts/deploy.sh --with-llamacpp # Core stack + local llama.cpp (Port 8080, Qwen 2.5 1.5B Q4_K_M)
bash scripts/deploy.sh --with-ollama   # Core stack + local Ollama daemon (Port 11434, qwen2.5:1.5b)
```
**Dynamic `.env` Security**: [`.env.example`](.env.example) stores only safe `CHANGE_ME_*` placeholders. On first run, `scripts/deploy.sh` creates a gitignored `.env` (`chmod 600`) and populates every service credential dynamically using `<container_name>_<YYYY_MM_DD>_<random_hex>` (128-bit+ entropy for DB/Redis/MinIO, 192-bit for `SECRET_KEY`).

### 2. Manual Docker Compose & Horizontal Scaling
```bash
cp .env.example .env                   # Replace all CHANGE_ME_* values before booting
docker compose up --build -d
docker compose up -d --scale celery_worker=2  # Scale ML workers horizontally
docker compose down
```

### 3. Native Python (Without Docker)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[web]"                # Add ",worker" for local PyTorch training
cp .env.example .env && doctune-web    # Port 80 (falls back to 8080 if unprivileged)
```

## Local GGUF Models vs. Frontier APIs

- **Default Local GGUF (`qwen2.5-1.5b-instruct-q4_k_m.gguf`)**: Uses **`Q4_K_M`** (4-bit quantization, ~1.1 GB) so laptops and small CPUs run privately at zero cost. Upgrading to larger models (`7B`/`14B`/`32B`) or lighter quantization (`Q5_K_M`, `Q6_K`, `Q8_0`, `FP16`) improves reasoning and factual precision at higher RAM/VRAM cost.
- **Frontier Cloud Models (Opt-In)**: Configure your own API key in the Web UI (stored Fernet-encrypted in PostgreSQL) for Google Gemini, OpenAI, Anthropic Claude, DeepSeek, or xAI Grok. Details: [docs/user/configuration.md](docs/user/configuration.md).

## What “Running” Looks Like

| Component | URL / Endpoint | Purpose |
| :--- | :--- | :--- |
| **Web Studio UI** | `http://localhost` | Dashboard, live loss curves, RAG & model playground |
| **FastAPI Swagger / Health** | `http://localhost/api/docs` • `GET /health` | Interactive API docs & container readiness (`HTTP 200`) |
| **MinIO Console / Dozzle** | `http://127.0.0.1:9001` • `http://127.0.0.1:8888` | S3 browser & opt-in live container logs |

## Something Went Wrong?

- **Port 80 or 5432 in use**: Update `WEB_PORT` or `POSTGRES_PORT` in `.env` and re-run `bash scripts/deploy.sh`.
- **Production boot error (`SECRET_KEY`)**: Run `bash scripts/deploy.sh` or replace `CHANGE_ME_*` in `.env` with a strong random secret ($\ge 24$ chars).
- **Out of Memory during training**: Lower `per_device_train_batch_size` to `1` or `2` and use `QLoRA (4-bit)`.
- Full guide: [docs/user/troubleshooting.md](docs/user/troubleshooting.md).

## Repository Standards, Contributing & License

We stage work on **`dev`** and merge verified releases into **`main`** (tagged for GitHub Release `.zip` archives).

- **Contribute**: [CONTRIBUTING.md](CONTRIBUTING.md) • [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Governance & Meta**: [SECURITY.md](SECURITY.md) • [CHANGELOG.md](CHANGELOG.md) • [AUTHORS.md](AUTHORS.md) • [CITATION.cff](CITATION.cff)
- **License**: **Apache License 2.0** — see [LICENSE](LICENSE).

## Software Engineers

- **Architecture & Communication**: [docs/architecture/overview.md](docs/architecture/overview.md) • [docs/architecture/communication.md](docs/architecture/communication.md)
- **Scaling & GCP Deployment**: [docs/architecture/deployment.md](docs/architecture/deployment.md)
- **Privacy, Multi-Tenancy & Threat Model**: [docs/architecture/threat-model.md](docs/architecture/threat-model.md) • [docs/engineering/security.md](docs/engineering/security.md)
- **Making Changes**: [docs/engineering/making-changes.md](docs/engineering/making-changes.md)
