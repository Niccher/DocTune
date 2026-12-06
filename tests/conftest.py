"""
tests/conftest.py
-----------------
Shared pytest configuration and fixtures for DocTune Studio.
Ensures ``src/`` is importable and provides isolated runtime directory fixtures.
"""

import os
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("DOCTUNE_ENV", "testing")
os.environ.setdefault("SECRET_KEY", "test_secret_key_for_pytest_suite_32bytes!")


@pytest.fixture
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide a hermetic temporary runtime directory for tests that write files."""
    data_dir = tmp_path / "var"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DOCTUNE_DATA_DIR", str(data_dir))
    return data_dir
