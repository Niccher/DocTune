# Contributing to DocTune Studio

Thank you for your interest in contributing to **DocTune Studio**!

DocTune Studio is an active, **work-in-progress hobby project** engineered to **scale cleanly to larger datasets and multi-GPU workloads**. Whether you are a fellow hobbyist coder, ML engineer, frontend tinkerer, or documentation writer, we warmly welcome contributions ranging from bug fixes and docs improvements to new Teacher LLM presets, UI refinements, and pipeline optimizations.

Please take a moment to review these guidelines before submitting code.

---

## 1. Code of Conduct

All contributors and participants are expected to adhere to our [Code of Conduct](CODE_OF_CONDUCT.md). Please report unacceptable behavior to `domi777nicch@gmail.com`.

---

## 2. Architectural Invariants

To keep the platform clean, predictable, and scalable, all contributions must respect these foundational design rules:

1. **User `README.md` Rule ($\le 150$ lines)**:
   The root [`README.md`](README.md) is strictly for **operators running the system**. Keep setup instructions concise. In-depth architecture, C4 diagrams, and developer notes belong in [`docs/`](docs/).
2. **Canonical REST API Versioning (`/api/v1/*`)**:
   All new domain REST API endpoints must be prefixed with `/api/v1/*` (OpenAI-compatible inference endpoints live under `/v1/*`). Only operational probes (`/health`) and streaming sockets (`/ws/*`) reside at root.
3. **Decoupled Container Dependencies**:
   The web dashboard ([`docker/web.Dockerfile`](docker/web.Dockerfile)) must remain lightweight and fast. Never add heavy CUDA training dependencies (`transformers`, `accelerate`, `bitsandbytes`, `trl`) to the `[web]` extra in [`pyproject.toml`](pyproject.toml). Heavy training and data prep run inside the Celery worker ([`docker/worker.Dockerfile`](docker/worker.Dockerfile), `[worker]` extra).
4. **Multi-Tier Hardware Clamping**:
   Never allow raw user input to allocate unchecked CPU threads or GPU counts. All resource modifications must pass through [`ConfigService`](src/doctune/services/config_service.py) to clamp parameters to physical host limits.
5. **Unified Runtime State (`./var/`)**:
   All mutable runtime artifacts (SQLite DB, ChromaDB vectorstore, uploaded raw documents, datasets, checkpoints, scratch files) live under `./var/` (`DOCTUNE_DATA_DIR`) and are never committed to Git.

---

## 3. Local Development Setup

### Native Python Environment (Without Docker)

```bash
# 1. Clone repository and checkout the dev staging branch
git clone https://github.com/Niccher/DocTune.git
cd DocTune
git checkout dev

# 2. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install package in editable mode with web + dev extras
pip install -e ".[web,dev]"
# Optional: install ML worker extras if testing fine-tuning locally
pip install -e ".[worker]"

# 4. Copy configuration
cp .env.example .env

# 5. Launch local Web Studio (default port 80, auto-falls back to 8080 if unprivileged)
doctune-web --reload
```

### Docker Compose Mode

```bash
# Build and start the core stack (postgres, redis, minio, web, celery_worker, celery_beat)
docker compose up --build -d

# Stream web container logs
docker compose logs -f web
```

---

## 4. Running Automated Tests

Before submitting any Pull Request / Merge Request, ensure that the entire test suite passes cleanly:

```bash
# Run full unit, integration, and e2e test suite
.venv/bin/pytest -q

# Optional: run linter
.venv/bin/ruff check src tests
```

See [docs/engineering/testing.md](docs/engineering/testing.md) for details on test suites under `tests/unit/`, `tests/integration/`, and `tests/e2e/`.

---

## 5. Git Branching & Commit Conventions

### Two-Branch Workflow (`dev` → `main`)

DocTune Studio maintains two permanent branches:
- **`main`**: Stable release branch. Never push work-in-progress commits directly here.
- **`dev`**: Active integration and staging branch where all completed work is staged and verified before opening a **Merge Request / Pull Request** into `main`.

For feature or fix branches, branch off `dev` using descriptive prefixes:
* `feat/add-vllm-support` (New features)
* `fix/prevent-memory-leak` (Bug fixes)
* `docs/update-gcp-deployment` (Documentation)
* `refactor/clean-routes` (Code restructuring)
* `test/add-dataset-tests` (Testing additions)

### Conventional Commits

We follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```text
<type>(<scope>): <short description>

[optional body explaining motivation and context]

[optional footer(s), e.g., BREAKING CHANGE or Closes #123]
```

**Common types**: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`.

---

## 6. Submitting a Pull Request / Merge Request

1. Fork the repository on GitHub and create your feature branch from **`dev`**.
2. Implement your changes following PEP 8 style standards (`ruff`).
3. Add or update automated tests under [`tests/unit/`](tests/unit/) or [`tests/integration/test_web.py`](tests/integration/test_web.py).
4. Update documentation in [`docs/`](docs/) if modifying API contracts, container topology, or architecture.
5. Push your branch and open a Pull Request / Merge Request targeting **`dev`** (maintainers periodically merge verified `dev` releases into `main`).
6. Include a clear summary of **what changed**, **why**, and **how it was tested** in your PR description.
