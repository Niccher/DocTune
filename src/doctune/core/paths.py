"""
doctune.core.paths
------------------
Single source of truth for repository, configuration, and unified runtime
directories (defaulting to ``<PROJECT_ROOT>/var`` or ``DOCTUNE_DATA_DIR``).
"""

import os
from pathlib import Path


def _detect_project_root() -> Path:
    env_root = os.getenv("DOCTUNE_ROOT")
    if env_root:
        return Path(env_root).resolve()
    # src/doctune/core/paths.py -> parents[3] == repository root
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "pyproject.toml").exists() or (candidate / "config").exists():
        return candidate
    return Path.cwd().resolve()


PROJECT_ROOT: Path = _detect_project_root()
PACKAGE_ROOT: Path = Path(__file__).resolve().parents[1]
WEB_ROOT: Path = PACKAGE_ROOT / "web"

# Unified gitignored runtime state root
DATA_ROOT: Path = Path(os.getenv("DOCTUNE_DATA_DIR", PROJECT_ROOT / "var")).resolve()

# Runtime configuration directory (auto-bootstrapped settings.json)
CONFIG_DIR: Path = Path(os.getenv("DOCTUNE_CONFIG_DIR", DATA_ROOT / "config")).resolve()
CONFIG_FILE: Path = CONFIG_DIR / "settings.json"

DB_DIR: Path = DATA_ROOT / "db"
DB_PATH: Path = DB_DIR / "studio.db"

RAW_DOCS_DIR: Path = DATA_ROOT / "raw_documents"
DATA_DIR: Path = DATA_ROOT / "datasets"
DEFAULT_JSONL: Path = DATA_DIR / "private_docs.jsonl"
VECTORSTORE_DIR: Path = DATA_ROOT / "vectorstore"

ARTIFACTS_ROOT: Path = Path(os.getenv("ARTIFACTS_ROOT", DATA_ROOT)).resolve()
RUNS_DIR: Path = ARTIFACTS_ROOT / "runs"

OUTPUTS_DIR: Path = DATA_ROOT / "outputs"
OUTPUT_FFT_DIR: Path = OUTPUTS_DIR / "fft"
OUTPUT_LORA_DIR: Path = OUTPUTS_DIR / "lora"
OUTPUT_QLORA_DIR: Path = OUTPUTS_DIR / "qlora"
OUTPUT_MERGED_DIR: Path = OUTPUTS_DIR / "merged"
OUTPUT_GGUF_DIR: Path = OUTPUTS_DIR / "gguf"

STORAGE_DIR: Path = DATA_ROOT / "storage"
SCRATCH_DIR: Path = DATA_ROOT / "scratch"


def ensure_runtime_dirs() -> None:
    """Create standard runtime directories under DATA_ROOT if they do not exist."""
    for directory in (
        CONFIG_DIR,
        DATA_ROOT,
        DB_DIR,
        RAW_DOCS_DIR,
        DATA_DIR,
        VECTORSTORE_DIR,
        RUNS_DIR,
        OUTPUTS_DIR,
        STORAGE_DIR,
        SCRATCH_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
