# Data Architecture & Storage Design

DocTune Studio divides storage into **Structured Relational Metadata (PostgreSQL 16 / SQLite fallback)**, **High-Volume Binary Object Storage (MinIO S3)**, and an **Embedded Vector Store (ChromaDB in `./var/vectorstore/`)**.

---

## 1. Relational Entity Relationship Diagram (ERD)

Derived directly from [`src/doctune/db/models.py`](../../src/doctune/db/models.py):

```mermaid
erDiagram
    USERS ||--o{ SESSIONS : authenticates
    USERS ||--o{ PROJECT_MEMBERS : belongs_to
    PROJECTS ||--o{ PROJECT_MEMBERS : has
    PROJECTS ||--o{ API_KEYS : scopes
    PROJECTS ||--o{ PROVIDER_CREDENTIALS : encrypts
    PROJECTS ||--o{ JOBS : queues
    PROJECTS ||--o{ RUNS : scopes
    PROJECTS ||--o{ DATASETS : owns
    DATASETS ||--o{ DATASET_VERSIONS : snapshots
    RUNS ||--o{ METRIC_POINTS : logs
    RUNS ||--o{ CHECKPOINTS : produces
    CHECKPOINTS ||--o{ EVAL_BENCHMARKS : evaluated_by
    CHECKPOINTS ||--o{ PLAYGROUND_LOGS : tested_in
    UPLOADED_DOCUMENTS ||--o{ DATASET_SAMPLES : generates

    USERS {
        int id PK
        string email UK
        string username UK
        string hashed_password
        string role "admin / operator / viewer"
        bool is_active
        datetime created_at
    }

    PROJECTS {
        string id PK "e.g. proj_default"
        string name
        string slug UK
        bigint storage_quota_bytes
        int created_by FK
        datetime created_at
    }

    PROJECT_MEMBERS {
        int id PK
        string project_id FK
        int user_id FK
        string role "admin / operator / viewer"
    }

    SESSIONS {
        string id PK "sess_..."
        string token_hash UK "SHA-256"
        int user_id FK
        datetime expires_at
        datetime revoked_at
    }

    API_KEYS {
        string id PK "key_..."
        string project_id FK
        int user_id FK
        string key_hash UK "SHA-256 of dt_live_..."
        string prefix
        string role
        datetime revoked_at
    }

    PROVIDER_CREDENTIALS {
        string id PK
        string project_id FK
        string provider "openai / anthropic / huggingface"
        text key_ciphertext "Fernet encrypted"
    }

    JOBS {
        string id PK "job_..."
        string project_id FK
        string run_id
        string type "TRAINING / EVAL / DATA_PREP / MERGE / GGUF_EXPORT"
        string status "QUEUED / ASSIGNED / RUNNING / COMPLETED / FAILED / CANCELLED"
        string celery_task_id
        datetime heartbeat_at
    }

    RUNS {
        string id PK
        string project_id FK
        string job_type "TRAINING_QLORA / TRAINING_LORA / DATA_PREP / MERGE"
        string method "qlora / lora / fft / dpo"
        string model_id
        string status "PENDING / RUNNING / COMPLETED / FAILED / ABORTED"
        string dataset_version
        string dataset_hash
        json config_json
        json manifest_json
        datetime created_at
    }

    METRIC_POINTS {
        int id PK
        string run_id FK
        int step
        float epoch
        float loss
        float eval_loss
        float learning_rate
    }

    CHECKPOINTS {
        string id PK
        string project_id FK
        string run_id FK
        string name
        string adapter_type "qlora / lora / merged / fft / gguf"
        string s3_bucket
        string s3_key
        float size_mb
        float bleu_score
        float rouge_score
        float perplexity
    }

    DATASETS {
        string id PK "ds_..."
        string project_id FK
        string name
        string source_format "jsonl / alpaca / openai / parquet / csv / hf"
    }

    DATASET_VERSIONS {
        string id PK
        string dataset_id FK
        string project_id FK
        string version_tag
        string file_path
        string file_hash "SHA-256"
        int sample_count
    }

    UPLOADED_DOCUMENTS {
        string id PK
        string project_id FK
        string filename
        string file_hash "SHA-256"
        string s3_bucket
        string s3_key
        bigint size_bytes
        int chunk_count
    }

    DATASET_SAMPLES {
        string id PK
        string project_id FK
        string document_id FK
        text user_instruction
        text assistant_response
        string status "APPROVED / REJECTED / EDITED"
    }

    EVAL_BENCHMARKS {
        string id PK
        string checkpoint_id FK
        string test_suite_name
        float bleu_score
        float rouge_l
        float perplexity
    }

    PLAYGROUND_LOGS {
        string id PK
        string checkpoint_id FK
        text prompt
        text base_model_response
        text tuned_model_response
        string rating "thumbs_up / thumbs_down"
    }

    AUDIT_LOGS {
        int id PK
        datetime timestamp
        string actor_name
        string action
        string resource_type
        string status
        string request_id
    }

    SYSTEM_SETTINGS {
        string key PK
        json value_json
        int version
    }
```

---

## 2. MinIO S3 Bucket Hierarchy

```text
MinIO Object Storage/
├── doc-tune-raw-docs/
│   ├── raw_documents/company_policy_v2.pdf
│   └── raw_documents/financial_report_2025.docx
├── doc-tune-datasets/
│   ├── 2026-11-04_run_1/private_docs.jsonl
│   └── 2026-11-04_run_1/eval_docs.jsonl
├── doc-tune-checkpoints/
│   └── run_1730732800/
│       ├── adapter_model.safetensors    (168 MB)
│       ├── adapter_config.json          (1.2 KB)
│       ├── special_tokens_map.json      (500 B)
│       └── tokenizer.json               (9.1 MB)
└── doc-tune-merged-models/
    └── run_1730732800_merged_16bit/
        ├── model-00001-of-00004.safetensors
        ├── model.safetensors.index.json
        └── config.json
```

---

## 3. Embedded Vector Store Architecture (ChromaDB + SQLite/HNSW)

DocTune Studio uses an in-process, zero-container vector storage engine implemented via `chromadb.PersistentClient` inside the unified runtime root (`DOCTUNE_DATA_DIR`, defaulting to `./var/`).

```text
var/vectorstore/
├── chroma.sqlite3          # SQLite relational metadata (collections, documents, chunk offsets)
└── [uuid]/                 # HNSW binary vector indices (L2/cosine dense embeddings)
    ├── data_level0.bin
    ├── header.bin
    ├── hex_index.bin
    └── link_list.bin
```

### Storage Characteristics

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| **Persistence Engine** | SQLite + HNSW (`chromadb.PersistentClient`) | In-process relational + vector persistence |
| **Mount Path** | `./var/vectorstore/` | Persisted via `var_data` volume at `/app/var/vectorstore` |
| **Container Footprint** | **0 additional containers** | Runs directly within `doctune-web` / worker threads |
| **Collection Partitioning** | `doctune_{project_id}` | Strict multi-tenant isolation per project |
| **Dense Embedder** | `BAAI/bge-small-en-v1.5` (384-d) | Local CPU/GPU sentence embeddings |
| **Lexical Index** | Dynamic in-memory BM25 | Fast token-frequency search combined via RRF ($k=60$) |

### Chunk Metadata Schema

Each indexed chunk in ChromaDB is annotated with verifiable citation metadata:

```json
{
  "chunk_id": "chunk_042_a1b2c3d4",
  "doc_id": "doc_998",
  "document_name": "2026_Corporate_Failover_SOP.pdf",
  "chunk_index": 42,
  "byte_start": 12480,
  "byte_end": 14120,
  "token_count": 486,
  "sha256_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "project_id": "default"
}
```
