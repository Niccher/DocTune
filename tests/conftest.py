"""
tests/conftest.py
-----------------
Shared pytest configuration and fixtures for DocTune Studio.
Ensures ``src/`` is importable and provides isolated runtime directory fixtures.
"""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("DOCTUNE_ENV", "testing")
os.environ.setdefault("SECRET_KEY", "test_secret_key_for_pytest_suite_32bytes!")

# Isolate runtime state (SQLite DB, settings.json, datasets, artifacts, outputs)
# into a temporary directory before any doctune.* module imports doctune.core.paths.
if "DOCTUNE_DATA_DIR" not in os.environ:
    _SESSION_TEMP_DIR = Path(tempfile.mkdtemp(prefix="doctune_pytest_"))
    os.environ["DOCTUNE_DATA_DIR"] = str(_SESSION_TEMP_DIR)
    os.environ.setdefault("DOCTUNE_CONFIG_DIR", str(_SESSION_TEMP_DIR / "config"))
    os.environ.setdefault("ARTIFACTS_ROOT", str(_SESSION_TEMP_DIR))
    os.environ.setdefault(
        "DATABASE_URL",
        f"sqlite:///{(_SESSION_TEMP_DIR / 'db' / 'studio.db').as_posix()}",
    )
    atexit.register(shutil.rmtree, _SESSION_TEMP_DIR, True)


@pytest.fixture
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide a hermetic temporary runtime directory for tests that write files."""
    data_dir = tmp_path / "var"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DOCTUNE_DATA_DIR", str(data_dir))
    return data_dir
