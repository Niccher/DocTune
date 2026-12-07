# Runbook: Backup & Disaster Recovery

Procedures for snapshotting PostgreSQL databases and archiving MinIO S3 object buckets.

---

## 1. Automated PostgreSQL Snapshot

```bash
# Create timestamped SQL dump
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
docker compose exec -T postgres pg_dump -U doctune doctune_studio > "backup_pg_${TIMESTAMP}.sql"
echo "PostgreSQL backup created: backup_pg_${TIMESTAMP}.sql"
```

### Restoring PostgreSQL from Snapshot
```bash
# Restore SQL dump into container
cat "backup_pg_${TIMESTAMP}.sql" | docker compose exec -T postgres psql -U doctune -d doctune_studio
```

---

## 2. MinIO S3 Checkpoint Archival

Use a one-off `minio/mc` container attached to the `doctune_network` (or a locally installed `mc` CLI against `http://127.0.0.1:9000`) to mirror buckets using credentials from `.env`:

```bash
# Load MINIO_ROOT_USER and MINIO_ROOT_PASSWORD from .env
set -a && source .env && set +a

# Mirror all checkpoints to a local archive directory using an ephemeral mc container
mkdir -p ./backups/checkpoints_archive
docker run --rm \
  --network doctune_network \
  -v "$(pwd)/backups/checkpoints_archive:/backup" \
  -e "MC_HOST_myminio=http://${MINIO_ROOT_USER}:${MINIO_ROOT_PASSWORD}@minio:9000" \
  minio/mc:RELEASE.2025-02-15T10-36-16Z \
  mirror myminio/doc-tune-checkpoints /backup
```
