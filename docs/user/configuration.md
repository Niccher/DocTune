# Configuration Reference

All user-configurable options are managed via the gitignored `.env` file at the repository root, bootstrapped from [`.env.example`](../../.env.example).

---

## 1. How `.env.example` & Dynamic Secret Generation Work

- **`.env.example` (committed to Git)**: Contains **only safe `CHANGE_ME_*` placeholders** and non-sensitive defaults. Never commit real passwords, signing keys, or API keys to Git.
- **`.env` (runtime only, `chmod 600`, gitignored)**: When you run `bash scripts/deploy.sh`, it copies `.env.example` → `.env` on first run and dynamically replaces any empty or `CHANGE_ME_*` credential using a traceable, URL-safe format:

```text
<container_name>_<YYYY_MM_DD>_<random_hex>
```

| Environment Key | Generated Prefix | Random Entropy | Notes |
| :--- | :--- | :--- | :--- |
| `SECRET_KEY` | `doctune_web_YYYY_MM_DD_` | 24 bytes (48 hex chars / 192-bit) | Signs sessions & derives Fernet encryption keys |
| `POSTGRES_PASSWORD` | `doctune_postgres_YYYY_MM_DD_` | 16 bytes (32 hex chars / 128-bit) | Also populates `DATABASE_URL` & `DATABASE_URL_SYNC` |
| `REDIS_PASSWORD` | `doctune_redis_YYYY_MM_DD_` | 16 bytes (32 hex chars / 128-bit) | Also populates `REDIS_URL` & `CELERY_*` |
| `MINIO_ROOT_PASSWORD` / `S3_SECRET_KEY` | `doctune_minio_YYYY_MM_DD_` | 16 bytes (32 hex chars / 128-bit) | Authenticates MinIO S3 API & console |

> **Fail-Closed Startup Guard**: When `DOCTUNE_ENV=production`, `AuthService.validate_startup_security()` refuses to start if `SECRET_KEY` is missing, shorter than 24 characters, or still contains a placeholder (`CHANGE_ME_*`, `change-this`).

---

## 2. Environment Variables Dictionary

| Variable | Service | Required | Default / Placeholder | Description |
| :--- | :--- | :--- | :--- | :--- |
| `APP_NAME` | `web` | No | `"DocTune Studio"` | Application title rendered across the UI |
| `DOCTUNE_ENV` | `web` | Yes | `production` | Runtime mode (`production` enforces strict `SECRET_KEY` validation) |
| `WEB_PORT` | `web` | Yes | `80` | External HTTP host port for FastAPI & AdminLTE UI |
| `SECRET_KEY` | `web` / `worker` | Yes | `CHANGE_ME_*` *(auto-generated)* | Cryptographic secret for sessions & Fernet encryption |
| `AUTH_ENABLED` | `web` | Yes | `true` | Enforce user login, CSRF, and project RBAC middleware |
| `DOCTUNE_DATA_DIR` | `web` / `worker` | No | `./var` (`/app/var` in Docker) | Unified runtime state root (DB, vectorstore, raw docs, runs) |
| `POSTGRES_DB` / `POSTGRES_USER` | `postgres` | Yes | `doctune_studio` / `doctune` | Relational database name and user |
| `POSTGRES_PASSWORD` | `postgres` | Yes | `CHANGE_ME_*` *(auto-generated)* | Database password |
| `POSTGRES_PORT` | `postgres` | Yes | `5432` | Loopback host port (`127.0.0.1:5432`) |
| `REDIS_PASSWORD` | `redis` | Yes | `CHANGE_ME_*` *(auto-generated)* | Redis `--requirepass` broker password |
| `REDIS_PORT` | `redis` | Yes | `6379` | Loopback host port (`127.0.0.1:6379`) |
| `MINIO_ROOT_USER` | `minio` | Yes | `minioadmin` | S3 administrative access key |
| `MINIO_ROOT_PASSWORD` | `minio` | Yes | `CHANGE_ME_*` *(auto-generated)* | S3 administrative secret key |
| `MINIO_PORT` / `MINIO_CONSOLE_PORT` | `minio` | Yes | `9000` / `9001` | Loopback S3 API and console ports |
| `S3_BUCKET_*` | `web` / `worker` | Yes | `doc-tune-raw-docs`, `-datasets`, `-checkpoints`, `-merged-models` | MinIO / S3 bucket names |
| `DOZZLE_PORT` | `dozzle` | No | `8888` | Opt-in (`--profile monitoring`) log viewer port |
| `HF_TOKEN` | `celery_worker` | Cond. | *(empty)* | Hugging Face token for gated models (e.g., Llama 3) |
| `MAX_CPU_THREADS` / `MAX_RAM_GB` | `celery_worker` | No | `7` / `13` | Safety ceilings enforced by `ConfigService` |
| `*_MEM_LIMIT` / `*_CPUS` | All services | No | `2g`/`2.0` (`web`), `12g`/`4.0` (`worker`) | Docker container vertical scaling ceilings |

---

## 3. Local GGUF Quantization & Frontier LLM Models

DocTune Studio supports both **100% private, zero-cost local GGUF inference** (`llama.cpp` / `Ollama`) and **opt-in cloud Frontier Models**.

### Default Local Model & Why `Q4_K_M` Is Used

| Engine | Default Model | Quantization | Approx. Size | Context | Why This Default |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **llama.cpp** (`scripts/deploy_llamacpp.sh`) | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | **`Q4_K_M`** (4-bit K-quant medium) | ~1.1 GB | 4096 | Runs comfortably on standard CPU laptops / small VMs via AVX2/NEON with fast token speed and minimal quality loss vs. FP16 |
| **Ollama** (`scripts/deploy_ollama.sh`) | `qwen2.5:1.5b` | **`Q4_K_M`** (Ollama default 4-bit) | ~1.0 GB | 4096 | Zero-cost air-gapped Teacher LLM & local playground inference |

`scripts/deploy_llamacpp.sh` also ships presets for `--model 0.5b` (~390 MB, ultra-low RAM) and `--model 7b` (~4.7 GB, higher reasoning quality), or any custom GGUF via `--model-url` / `--model-path`.

### Trade-Offs: Larger Parameter Models & Lighter Quantization

- **Larger Parameter Models (`7B`, `8B`, `14B`, `32B`)**:
  - **Benefits**: Dramatically stronger multi-step reasoning, cleaner instruction following, richer synthetic Q&A generation from complex documents, and lower hallucination rates.
  - **Cost**: Requires proportionally more RAM/VRAM (e.g., a `7B Q4_K_M` needs ~5–6 GB RAM/VRAM; a `14B Q4_K_M` needs ~10–12 GB) and benefits strongly from an NVIDIA GPU (`docker-compose.gpu.yml`).
- **Less Aggressive Quantization (`Q5_K_M`, `Q6_K`, `Q8_0`, `FP16`)**:
  - **Benefits**: Preserves more numerical precision in model weights, reducing perplexity and improving fidelity on dense technical, legal, medical, or numerical tables.
  - **Cost**: Larger file size and memory bandwidth demand (e.g., `Q8_0` is roughly $2\times$ the size of `Q4_K_M`, and `FP16` is ~$4\times$), which reduces tokens/second on CPU-only machines.

### Using Frontier Cloud Models (API Key Required)

When you need frontier-class synthetic Q&A generation or evaluation, DocTune Studio includes built-in OpenAI-compatible presets in `TeacherService` for:
- **Google Gemini** (`gemini-2.5-flash`, `gemini-2.5-pro`)
- **OpenAI** (`gpt-4o-mini`, `gpt-4o`, `o3-mini`)
- **Anthropic Claude** (`claude-3-5-sonnet-latest`, `claude-3-5-haiku-latest`)
- **DeepSeek** (`deepseek-chat`, `deepseek-reasoner`)
- **xAI Grok** (`grok-2-latest`)
- **Custom OpenAI-compatible endpoints** (vLLM, LM Studio, LocalAI, TGI)

> **Privacy & Key Storage**: Cloud frontier models are strictly **opt-in**—zero document chunks leave your host unless you configure a remote provider. API keys entered in the Web Studio are encrypted at rest using Fernet (`provider_credentials` table) and never echoed back in plaintext API responses. For sensitive documents, enable the built-in **PII Redactor** before calling any remote Teacher LLM.
