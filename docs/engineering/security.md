# Security, Credential Isolation & Data Governance

Security practices and operational controls for handling secrets, multi-tenant documents, and model weights in DocTune Studio.

---

## 1. Dynamic Secrets & Environment Hygiene

* **`.env.example` Placeholder Contract**: Committed to Git with `CHANGE_ME_*` placeholders only—never real passwords or tokens.
* **Automated Secret Bootstrapping**: `bash scripts/deploy.sh` creates `.env` (`chmod 600`, gitignored) and generates traceable, URL-safe secrets formatted as `<container_name>_<YYYY_MM_DD>_<random_hex>` (128-bit+ entropy for PostgreSQL, Redis, and MinIO; 192-bit for `SECRET_KEY`).
* **Production Fail-Closed Check**: `AuthService.validate_startup_security()` refuses to start when `DOCTUNE_ENV=production` if `SECRET_KEY` is missing, shorter than 24 characters, or still a placeholder (`CHANGE_ME_*` / `change-this`).
* **Third-Party & Frontier API Keys**: Stored encrypted at rest using Fernet in `provider_credentials`, masked in UI password fields, and never returned in plaintext API responses.

## 2. Multi-Tenant Data Governance & Privacy

* **Project RBAC**: Every authenticated non-admin request is checked against `ProjectMember` (`viewer`, `operator`, `admin`) in `auth_session_middleware`; unauthorized project access returns `403`.
* **Storage & Vector Isolation**: Database rows are filtered by `project_id`, ChromaDB collections are partitioned as `doctune_{project_id}`, and document uploads are prefixed by `{project_id}/` in MinIO S3 and isolated on disk via `safe_resolve()`.
* **Local-First Privacy & PII Redaction**: Uploaded documents never leave your host unless an operator explicitly configures a remote Frontier Teacher LLM. Enable `src/doctune/pipeline/pii_redactor.py` to mask PII before external calls.
* **Auditability**: State-modifying actions are recorded in the immutable `audit_logs` table with actor identity, IP, endpoint, and request ID.
* **Artifact Delivery**: Checkpoints in MinIO are served via short-lived presigned URLs rather than raw host filesystem paths.

For the full STRIDE analysis and scaling privacy checklist, see [Threat Model & Data Governance](../architecture/threat-model.md).
