# Threat Model, Privacy & Data Governance Architecture

DocTune Studio follows the **STRIDE** methodology and defense-in-depth multi-tenant isolation to protect private documents, model weights, and API credentials from small-group deployments (~1–20 users) up to larger scaled installations.

---

## 1. STRIDE Threat Analysis Matrix

| Threat Category | Potential Attack Vector | System Defense & Mitigation |
| :--- | :--- | :--- |
| **Spoofing** | Unauthorized user injecting training jobs or hijacking sessions | Server-side hashed sessions (`SHA-256` split tokens in `sessions`), double-submit CSRF tokens (`doctune_csrf` + `X-CSRF-Token`), programmatic Bearer API keys (`dt_live_*`), and fail-closed `SECRET_KEY` validation in production |
| **Tampering** | Checkpoint weights or files corrupted / path-traversal overwrite | MinIO S3 HMAC v4 signatures, SHA-256 dataset & document fingerprinting, and `doctune.core.paths.safe_resolve()` rejecting `..`, NUL bytes, and symlink escapes |
| **Repudiation** | Operator deleting run history or untracked state mutations | Immutable append-only `audit_logs` (recording actor, IP, endpoint, resource, request ID, status) and `metric_points` history |
| **Information Disclosure** | Cross-tenant data leak, SSRF, or credential exposure | Project-membership middleware (`403` on unauthorized `project_id`), row-level `project_id` DB scoping, per-project ChromaDB collections (`doctune_{project_id}`), project-prefixed S3 keys & raw upload dirs, SSRF validation on outbound Teacher LLM URLs, and time-limited S3 presigned URLs |
| **Denial of Service** | Rogue request submitting extreme epochs/threads/batch sizes | Multi-Tier Boundary Clamping in `ConfigService` and container CPU/RAM limits in `docker-compose.yml` |
| **Elevation of Privilege** | Container breakout or cross-project RBAC escalation | Non-root container user (`appuser`, UID 1000) in `docker/web.Dockerfile` & `docker/worker.Dockerfile`; loopback-only (`127.0.0.1`) host bindings for Postgres, Redis, and MinIO; role hierarchy (`viewer` < `operator` < `admin`) enforced per project |

---

## 2. Data Governance & Multi-Tenant Isolation

How DocTune Studio guarantees that multiple users/tenants never experience data mixups:

1. **Tenant Boundary (`projects` + `project_members`)**: Every non-admin request is validated in `auth_session_middleware` (`src/doctune/web/main.py`) against `ProjectMember`. Requests targeting a `project_id` the user does not belong to are immediately rejected with `HTTP 403`.
2. **Relational Isolation**: All tenant entities (`runs`, `jobs`, `datasets`, `dataset_versions`, `uploaded_documents`, `dataset_samples`, `checkpoints`, `eval_benchmarks`, `playground_logs`, `api_keys`, `provider_credentials`) carry a `project_id` foreign key and are queried through project-scoped filters.
3. **Vector & File Isolation**:
   - **ChromaDB**: Each project gets its own isolated collection (`doctune_{project_id}`).
   - **MinIO S3 & Local Storage**: Uploaded documents are keyed under `{project_id}/{filename}` in S3 and stored in project-scoped directories under `./var/raw_documents/` (validated via `safe_resolve()`), preventing filename or hash collisions between tenants.
4. **PII Governance & Local-First Privacy**:
   - **Zero outbound transmission by default**: Documents, embeddings, and local `llama.cpp`/`Ollama` inference stay 100% on your host.
   - **Opt-in Cloud Teacher Guardrails**: Before sending chunks to a frontier API (Gemini, OpenAI, Claude, DeepSeek, Grok), operators can run the built-in PII Redactor (`src/doctune/pipeline/pii_redactor.py`) to strip emails, phone numbers, SSNs, and secrets.
5. **Privacy When Scaling Beyond ~20 Users**:
   - Terminate **HTTPS/TLS** (Nginx/Caddy) in front of `doctune-web` so session cookies and API keys are always encrypted in transit (`Strict-Transport-Security` header activates automatically on HTTPS).
   - Rotate dynamic `.env` credentials periodically (the `<container_name>_<YYYY_MM_DD>_<random_hex>` naming convention makes credential age immediately visible).
   - Enable encrypted-at-rest managed storage (Cloud SQL / RDS + GCS/S3 KMS) and enforce per-project `storage_quota_bytes` budgets.

---

## 3. Credential Isolation

* `.env.example` contains only `CHANGE_ME_*` placeholders; `scripts/deploy.sh` generates unique `.env` secrets (`chmod 600`, gitignored) per deployment.
* Third-party provider keys (OpenAI, Gemini, Anthropic, Hugging Face) are stored Fernet-encrypted in `provider_credentials`, masked in UI inputs, and never echoed back in plaintext API responses.
