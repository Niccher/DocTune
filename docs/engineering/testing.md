# Testing Guide & Quality Assurance

DocTune Studio maintains a layered automated test suite powered by **pytest** across unit, integration, and end-to-end tests:

- **Unit tests**: [`tests/unit/`](../../tests/unit/) (`test_security_core.py`, `test_backend_reliability.py`, `test_ml_pipeline.py`, `test_simulation.py`)
- **Integration tests**: [`tests/integration/`](../../tests/integration/) (`test_web.py`, `test_rag.py`, `test_export_gguf.py`, `test_audit_overhaul.py`)
- **End-to-end smoke tests**: [`tests/e2e/`](../../tests/e2e/) (`test_smoke_cpu.py`)

---

## 1. Running Automated Tests

```bash
# Execute the full test suite (166 tests)
.venv/bin/pytest -q

# Run a specific test suite
.venv/bin/pytest tests/unit/test_security_core.py -v
.venv/bin/pytest tests/integration/test_web.py -v
```

---

## 2. Test Coverage Areas

The automated regression suite validates:
* **Security & Multi-Tenancy**: Session token hashing, CSRF enforcement, API key scoping (`dt_live_*`), project membership RBAC, SSRF prevention, and canonical path traversal guards (`safe_resolve`).
* **Route Rendering**: All studio views (Dashboard, Data Prep, Training, Run Comparison `/experiments`, Checkpoints/Models, Playground, Admin).
* **System Telemetry & Hardware Bounds**: Host resource sampling, CPU/RAM/GPU boundary clamping, and port fallback checks.
* **Storage & S3 Integration**: MinIO S3 object storage upload, directory syncing, presigned URL generation, and local `./var/` fallback.
* **Database & Migrations**: Schema initialization, Alembic baseline checks, and state rehydration on server reboot.
* **Data Preparation & Ingestion**: Teacher LLM discovery, connection diagnostics, synthetic Q&A extraction, and PII redaction preview (`POST /api/v1/data-prep/preview-redaction`).
* **Dataset Versioning & Provenance**: Immutable snapshotting, SHA-256 fingerprinting, manifest tracking, and active dataset switching (`GET /api/v1/dataset/versions`, `POST /api/v1/dataset/versions/activate`).
* **Training Queue & Checkpoint Resumption**: FIFO queue ordering, auto-advancing on job completion, cancellation, and `--resume-from-checkpoint` state restoration across LoRA, QLoRA, and FFT.
* **Hyperparameter Sweeps & Run Comparison**: Combinatorial grid generation, limit clamping, and multi-series step-loss telemetry curve alignment.
* **Hugging Face Hub & Empirical RAG Benchmark**: Base model search, cache deduplication, private repo publishing, and 4-way RAG evaluation.
* **GGUF Export, Ollama & OpenAI Inference**: Quantization, Modelfile generation, `/v1/chat/completions` (SSE + non-streaming), and DPO preference pair export.
