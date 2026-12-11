# Database Architecture & Management

DocTune Studio supports dual-mode database operation: **PostgreSQL 16** for containerized/production environments and **SQLite** for zero-dependency local development and testing.

---

## 1. Engine & Pooling Configuration

* **Production / Docker (PostgreSQL)**: Connected via `psycopg2` (sync) and `asyncpg` (async) using `DATABASE_URL` / `DATABASE_URL_SYNC`. Utilizes connection pooling (`pool_size=10`, `max_overflow=20`, `pool_pre_ping=True`) to eliminate stale connections.
* **Development / Standalone (SQLite)**: If `DATABASE_URL` is unset, the application automatically mounts `./var/db/studio.db` (`DOCTUNE_DATA_DIR/db/studio.db`) using SQLite with `check_same_thread=False`.

---

## 2. Initializing & Migrating Schema

Tables are defined declaratively in [`src/doctune/db/models.py`](../../src/doctune/db/models.py) with Alembic migrations bundled under `src/doctune/db/migrations/`:

```bash
# Run Alembic migrations to latest revision
alembic upgrade head

# Or initialize tables directly via Python shell (local dev)
python -c "from doctune.db.session import init_db; init_db()"
```
