# Setup and Run Guide

This guide walks operators through provisioning and running DocTune Studio from a fresh machine.

---

## 1. Automated Deployment via `deploy.sh` (Recommended)

DocTune Studio includes an automated deployment pipeline in [`scripts/deploy.sh`](../../scripts/deploy.sh).

```bash
# Clone the repository
git clone https://github.com/Niccher/DocTune.git
cd DocTune

# Execute automated deployment pipeline
bash scripts/deploy.sh
```

### What `deploy.sh` Does Automatically:
1. **Dynamic IP Detection**: Automatically detects your public IP or primary LAN interface so all services bind cleanly.
2. **Resource Inspection**: Queries CPU architecture, RAM, swap space, and disk capacity. Pass `--create-swap` to opt in to provisioning a swapfile on low-memory hosts.
3. **Environment Patching**: Generates `.env` from `.env.example` with strong random secrets (`SECRET_KEY`, `POSTGRES_PASSWORD`, `REDIS_PASSWORD`, `MINIO_ROOT_PASSWORD`).
4. **Container Build & Launch**: Builds images with BuildKit and launches `postgres`, `redis`, `minio`, `web`, `celery_worker`, and `celery_beat`.
5. **Health Verification**: Polls PostgreSQL, Redis, MinIO, and FastAPI `/health` endpoints with retry loops.
6. **Bucket & Schema Initialization**: Runs Alembic database migrations and provisions required MinIO S3 buckets.
7. **Housekeeping & Timeline Summary**: Prunes dangling build layers and displays a formatted stage-by-stage execution summary.

---

## 2. Verifying a Healthy Deployment

Run `docker compose ps` to inspect running services:

```bash
$ docker compose ps
NAME                     IMAGE                                      COMMAND                  SERVICE          STATUS                   PORTS
doctune-postgres         postgres:16.4-alpine                       "docker-entrypoint.s…"   postgres         Up 2 minutes (healthy)   127.0.0.1:5432->5432/tcp
doctune-redis            redis:7.4-alpine                           "docker-entrypoint.s…"   redis            Up 2 minutes (healthy)   127.0.0.1:6379->6379/tcp
doctune-minio            minio/minio:RELEASE.2025-02-18T16-25-55Z   "/usr/bin/docker-ent…"   minio            Up 2 minutes (healthy)   127.0.0.1:9000->9000/tcp, 127.0.0.1:9001->9001/tcp
doctune-web              doctune-web:local                          "doctune-web --host …"   web              Up 2 minutes (healthy)   0.0.0.0:80->8000/tcp
doctune-celery-worker    doctune-celery-worker:local                "celery -A doctune.w…"   celery_worker    Up 2 minutes (healthy)
doctune-celery-beat      doctune-celery-worker:local                "celery -A doctune.w…"   celery_beat      Up 2 minutes
```

> **Optional Profiles**: Add `--profile monitoring` for `doctune-dozzle` (`127.0.0.1:8888`), `--profile ollama` for `doctune-ollama` (`127.0.0.1:11434`), or `--profile inference` for `doctune-llama-server` (`127.0.0.1:8080`).

---

## 3. Stopping and Restarting

```bash
# Graceful shutdown (preserves all database and S3 checkpoint volumes)
docker compose down

# Start containers again without rebuilding
docker compose up -d

# View real-time logs
docker compose logs -f web celery_worker
```
