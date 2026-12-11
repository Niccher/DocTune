# Communication Protocols & Sequences

Details of inter-container communication, authentication boundaries, and end-to-end task flows.

---

## 1. Inter-Service Communication Matrix

| Source | Destination | Transport | Protocol | Auth | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Browser** | `doctune-web` | TCP | HTTP/1.1 | Session Cookie + CSRF / API Key | UI pages, `/api/v1/*` REST API, `/v1/*` OpenAI API |
| **Browser** | `doctune-web` | TCP | WebSocket | Session / Token | Real-time log & loss curve streaming (`/ws/*`) |
| **Browser** | `doctune-minio` | TCP | HTTP/S3 | Presigned URL | Direct model artifact download |
| `doctune-web` | `doctune-postgres` | TCP | PostgreSQL Wire | User / Password | Reading & persisting projects, users, runs, jobs, metadata |
| `doctune-web` | `doctune-redis` | TCP | RESP | `REDIS_PASSWORD` (`--requirepass`) | Enqueuing Celery tasks & Pub/Sub subscription |
| `doctune-celery-worker` | `doctune-redis` | TCP | RESP | `REDIS_PASSWORD` (`--requirepass`) | Consuming `training_queue` / `data_prep_queue` & publishing metrics |
| `doctune-celery-beat` | `doctune-redis` / `postgres` | TCP | RESP / PG Wire | `REDIS_PASSWORD` / PG Auth | Periodic housekeeping & stale/orphan job reconciliation |
| `doctune-celery-worker` | `doctune-minio` | TCP | S3 REST (`boto3`) | S3 v4 HMAC | Uploading checkpoints & downloading datasets |
| `doctune-web` / `worker` | **Teacher LLM / Inference** | TCP | HTTP/HTTPS | Bearer Key / Host Loopback | Synthetic Q&A dataset generation & GGUF/Ollama inference (`host.docker.internal` or opt-in containers) |

> **Host Port Hygiene**: In `docker-compose.yml`, PostgreSQL (`5432`), Redis (`6379`), MinIO (`9000`/`9001`), Dozzle (`8888`), Ollama (`11434`), and `llama_server` (`8080`) are bound to `127.0.0.1` so they are never accidentally exposed on public LAN/WAN interfaces.

---

## 2. Training Sequence & Real-Time Loss Streaming

```mermaid
sequenceDiagram
    autonumber
    actor User as Operator / Browser
    participant Web as FastAPI Studio (:80 -> :8000)
    participant DB as PostgreSQL (:5432)
    participant Redis as Redis Broker & Pub/Sub (:6379)
    participant Worker as Celery ML Worker
    participant MinIO as MinIO S3 (:9000)

    User->>Web: POST /api/v1/training/start (method, epochs, batch_size, lora_r)
    Web->>DB: INSERT INTO jobs & runs (status='QUEUED' / 'PENDING')
    Web->>Redis: celery.send_task("task_train_model", run_id, config)
    Web-->>User: 200 OK {"status": "started", "job_id": run_id}

    User->>Web: Connect WebSocket /ws/stream
    Web->>Redis: SUBSCRIBE "run:{run_id}:stream"

    Worker->>Redis: BRPOP training_queue
    Worker->>DB: UPDATE runs SET status='RUNNING'
    Worker->>Worker: Execute PyTorch QLoRA / LoRA / FFT / DPO Step

    loop Every Training Step
        Worker->>Redis: PUBLISH "run:{run_id}:stream" {"step": 10, "loss": 1.42, "epoch": 0.25}
        Redis-->>Web: Message {"step": 10, "loss": 1.42}
        Web-->>User: WS Frame {"step": 10, "loss": 1.42}
        Note over User: ApexCharts plots point dynamically
    end

    Worker->>MinIO: PUT s3://doc-tune-checkpoints/{run_id}/adapter_model.safetensors
    Worker->>DB: UPDATE runs SET status='COMPLETED', completed_at=NOW()
    Worker->>Redis: PUBLISH "run:{run_id}:stream" {"status": "COMPLETED"}
    Redis-->>Web: Message {"status": "COMPLETED"}
    Web-->>User: WS Frame {"status": "COMPLETED"}
```
