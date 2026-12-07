"""
Unit tests for backend reliability, telemetry, queue dispatching,
auth hardening, dataset versioning, export fail-fast, and serving checks.
"""

import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from doctune.db.models import Base, Project, Run, User
from doctune.services.auth_service import (
    MAX_PASSWORD_LENGTH,
    PBKDF2_ITERATIONS,
    AuthService,
    hash_password,
    verify_password,
)
from doctune.services.config_service import FACTORY_DEFAULTS, ConfigService
from doctune.services.dataset_version_service import DatasetVersionService
from doctune.services.deployment_service import DeploymentService
from doctune.services.export_service import ExportService
from doctune.services.notification_service import NotificationService
from doctune.services.process_manager import _redact_command_args
from doctune.services.queue_manager import QueueManager, StorageQuotaExceededException
from doctune.web.state import MAX_LOSS_HISTORY, AppState


@pytest.fixture()
def sqlite_session():
    """Create an isolated in-memory SQLite database with all ORM tables."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = Session()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


# ── 1. AppState.add_loss_point & WebSocket broadcast ─────────────────────────


def test_add_loss_point_records_and_broadcasts_safely():
    app_state = AppState()

    good_ws = MagicMock()
    good_ws.send_json = AsyncMock()

    bad_ws = MagicMock()

    async def _fail_and_mutate(_payload):
        app_state.ws_clients.discard(bad_ws)
        raise RuntimeError("socket closed")

    bad_ws.send_json = AsyncMock(side_effect=_fail_and_mutate)
    app_state.ws_clients.add(good_ws)
    app_state.ws_clients.add(bad_ws)

    pt = asyncio.run(
        app_state.add_loss_point(
            step=10,
            loss=1.23456,
            epoch=0.5,
            eval_loss=1.11111,
            tokens_per_sec=120.456,
            vram_gb=6.789,
        )
    )

    assert pt == {
        "step": 10,
        "loss": 1.2346,
        "epoch": 0.5,
        "eval_loss": 1.1111,
        "tokens_per_sec": 120.46,
        "vram_gb": 6.79,
    }
    assert len(app_state.loss_history) == 1
    assert app_state.loss_history[0] == pt
    good_ws.send_json.assert_awaited_once_with({"type": "metric", "data": pt})
    assert bad_ws not in app_state.ws_clients


def test_add_loss_point_bounds_history():
    app_state = AppState()
    app_state.loss_history = [{"step": i, "loss": 1.0, "epoch": 0.0} for i in range(MAX_LOSS_HISTORY)]

    asyncio.run(app_state.add_loss_point(step=MAX_LOSS_HISTORY + 1, loss=0.5, epoch=1.0))

    assert len(app_state.loss_history) == MAX_LOSS_HISTORY
    assert app_state.loss_history[-1]["step"] == MAX_LOSS_HISTORY + 1
    assert app_state.loss_history[0]["step"] == 1


# ── 2. FACTORY_DEFAULTS deepcopy isolation & secret redaction ────────────────


def test_factory_defaults_deepcopy_isolation(tmp_path):
    cfg_file = tmp_path / "settings.json"
    svc = ConfigService(config_file=cfg_file)

    with patch("doctune.services.config_service._load_settings_from_db", return_value=None), patch(
        "doctune.services.config_service._save_settings_to_db"
    ):
        s1 = svc.get_settings()
        s1["server"]["app_name"] = "Mutated App"
        s1["training_defaults"]["lora"]["target_modules"].append("custom_proj")

        s2 = svc.get_settings()

    assert FACTORY_DEFAULTS["server"]["app_name"] == "DocTune Studio"
    assert "custom_proj" not in FACTORY_DEFAULTS["training_defaults"]["lora"]["target_modules"]
    assert s2["server"]["app_name"] == "DocTune Studio"
    assert "custom_proj" not in s2["training_defaults"]["lora"]["target_modules"]
    assert FACTORY_DEFAULTS["auth"]["secret_key"] == ""


def test_redact_settings_masks_secrets():
    raw = {
        "auth": {"secret_key": "super-secret"},
        "huggingface": {"token": "hf_abc123"},
        "data_prep": {"qa_generator": {"api_key": "sk-123"}},
        "integrations": {"wandb": {"api_key": "wb-456"}},
    }
    redacted = ConfigService.redact_settings(raw)
    assert redacted["auth"]["secret_key"] == "***REDACTED***"
    assert redacted["huggingface"]["token"] == "***REDACTED***"
    assert redacted["data_prep"]["qa_generator"]["api_key"] == "***REDACTED***"
    assert redacted["integrations"]["wandb"]["api_key"] == "***REDACTED***"
    # Original must not be mutated
    assert raw["auth"]["secret_key"] == "super-secret"


# ── 3. AuthService: validate_api_key, PBKDF2 600k, legacy compat ─────────────


def test_validate_api_key_enforces_expiry_and_is_active_and_updates_last_used(sqlite_session):
    auth = AuthService()
    proj = Project(id="proj_test", name="Test", slug="test-proj")
    sqlite_session.add(proj)

    active_user = User(
        email="active@example.com",
        username="activeuser",
        hashed_password=hash_password("StrongPass123!"),
        role="operator",
        is_active=True,
    )
    inactive_user = User(
        email="disabled@example.com",
        username="disableduser",
        hashed_password=hash_password("StrongPass123!"),
        role="operator",
        is_active=False,
    )
    sqlite_session.add_all([active_user, inactive_user])
    sqlite_session.commit()

    # 1. Valid active key -> succeeds and updates last_used_at
    raw_valid, rec_valid = auth.create_api_key(active_user.id, project_id="proj_test", name="valid", db=sqlite_session)
    assert rec_valid.last_used_at is None
    user, proj_id = auth.validate_api_key(raw_valid, db=sqlite_session)
    assert user is not None and user.id == active_user.id
    assert proj_id == "proj_test"
    sqlite_session.refresh(rec_valid)
    assert rec_valid.last_used_at is not None

    # 2. Expired key -> rejected
    raw_exp, rec_exp = auth.create_api_key(active_user.id, project_id="proj_test", name="expired", db=sqlite_session)
    rec_exp.expires_at = datetime.now(UTC) - timedelta(minutes=5)
    sqlite_session.commit()
    user_exp, proj_exp = auth.validate_api_key(raw_exp, db=sqlite_session)
    assert user_exp is None and proj_exp is None

    # 3. Inactive user -> rejected
    raw_inact, _ = auth.create_api_key(inactive_user.id, project_id="proj_test", name="inactive", db=sqlite_session)
    user_inact, proj_inact = auth.validate_api_key(raw_inact, db=sqlite_session)
    assert user_inact is None and proj_inact is None


def test_password_hashing_600k_legacy_compat_and_max_length():
    hashed = hash_password("MySecurePass!1")
    assert hashed.startswith(f"pbkdf2_sha256${PBKDF2_ITERATIONS}$")
    assert verify_password("MySecurePass!1", hashed)
    assert not verify_password("WrongPass!1", hashed)

    # Legacy 100k salt$hex hash still verifies
    salt = "0123456789abcdef0123456789abcdef"
    legacy_hex = hashlib.pbkdf2_hmac("sha256", b"LegacyPass123!", salt.encode("utf-8"), 100_000).hex()
    assert verify_password("LegacyPass123!", f"{salt}${legacy_hex}")

    # Max password length enforced
    too_long = "a" * (MAX_PASSWORD_LENGTH + 1)
    with pytest.raises(ValueError):
        hash_password(too_long)
    assert not verify_password(too_long, hashed)


def test_legacy_hmac_session_disabled_by_default(monkeypatch):
    monkeypatch.delenv("DOCTUNE_ALLOW_LEGACY_HMAC_TOKENS", raising=False)
    auth = AuthService()
    # 3-part legacy token format should be rejected by default
    assert auth.verify_session_token("1.1700000000.deadbeef") is None


# ── 4. QueueManager.dispatch_next & StorageQuotaExceededException ────────────


def test_queue_manager_dispatch_next_priority_and_normalization(sqlite_session):
    proj = Project(id="proj_q", name="Queue Project", slug="queue-proj")
    sqlite_session.add(proj)
    sqlite_session.commit()

    qm = QueueManager()
    r_low = qm.enqueue({"type": "TRAINING_LORA", "model_id": "m1"}, project_id="proj_q", priority=5, db=sqlite_session)
    r_high = qm.enqueue(
        {"job_type": "TRAINING_QLORA", "model_id": "m2"},
        project_id="proj_q",
        priority=20,
        db=sqlite_session,
    )

    assert r_low["status"] == "queued"
    assert r_high["status"] == "queued"

    claimed1 = asyncio.run(qm.dispatch_next(project_id="proj_q", db=sqlite_session))
    assert claimed1 is not None
    assert claimed1["job_id"] == r_high["job_id"]
    assert claimed1["status"] == "ASSIGNED"
    assert claimed1["job_type"] == "TRAINING_QLORA"

    claimed2 = asyncio.run(qm.dispatch_next(project_id="proj_q", db=sqlite_session))
    assert claimed2 is not None
    assert claimed2["job_id"] == r_low["job_id"]
    assert claimed2["job_type"] == "TRAINING_LORA"

    # Queue is now empty
    claimed3 = asyncio.run(qm.dispatch_next(project_id="proj_q", db=sqlite_session))
    assert claimed3 is None


def test_queue_manager_reraises_storage_quota_exceeded(sqlite_session, tmp_path):
    proj = Project(id="proj_quota", name="Quota Project", slug="quota-proj", storage_quota_bytes=10)
    sqlite_session.add(proj)
    existing_run = Run(id="run_big", project_id="proj_quota", job_type="TRAINING", model_id="m1", status="COMPLETED")
    sqlite_session.add(existing_run)
    sqlite_session.commit()

    run_dir = tmp_path / "runs" / "run_big"
    run_dir.mkdir(parents=True)
    (run_dir / "weights.bin").write_bytes(b"0" * 100)

    qm = QueueManager()
    with (
        patch("doctune.services.queue_manager.ARTIFACTS_ROOT", tmp_path),
        pytest.raises(StorageQuotaExceededException),
    ):
        qm.enqueue({"job_type": "TRAINING", "model_id": "m1"}, project_id="proj_quota", db=sqlite_session)


# ── 5. ExportService fail-fast on merge error ────────────────────────────────


def test_export_service_fails_fast_on_merge_error(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct"}),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake")

    svc = ExportService()
    with patch("doctune.services.export_service.RUNS_DIR", tmp_path / "runs"), patch(
        "doctune.pipeline.merge_adapters.run_merge",
        side_effect=RuntimeError("CUDA OOM during merge"),
    ), pytest.raises(RuntimeError, match="Adapter merge failed"):
        svc.export_one_click(run_id="run_fail", model_dir=str(adapter_dir))

    # Must NOT have copied unmerged adapter weights into merged_dir
    merged_dir = tmp_path / "runs" / "run_fail" / "merged"
    assert not (merged_dir / "adapter_model.safetensors").exists()


# ── 6. DatasetVersionService: SHA-256 dedup, single S3 upload, atomic manifest


def test_dataset_version_service_dedup_and_single_upload(tmp_path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    manifest_file = ds_dir / "manifest.json"
    default_jsonl = tmp_path / "private_docs.jsonl"
    monkeypatch.setattr("doctune.services.dataset_version_service.DATASETS_DIR", ds_dir)
    monkeypatch.setattr("doctune.services.dataset_version_service.MANIFEST_FILE", manifest_file)
    monkeypatch.setattr("doctune.services.dataset_version_service.DEFAULT_JSONL", default_jsonl)

    src = tmp_path / "sample.jsonl"
    src.write_text(
        json.dumps({"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]}) + "\n",
        encoding="utf-8",
    )

    mock_storage = MagicMock()
    mock_storage.bucket_datasets = "doctune-datasets"

    svc = DatasetVersionService()
    with patch("doctune.services.storage_service.storage_service", mock_storage), patch(
        "doctune.db.session.SessionLocal", None
    ):
        v1 = svc.create_version_from_file(src, tag="v1")
        # Only a single upload call (no duplicate s3_tag_key upload)
        assert mock_storage.upload_file.call_count == 1
        assert manifest_file.exists()

        # Second call with identical content deduplicates by SHA-256
        v2 = svc.create_version_from_file(src, tag="v2")
        assert v2["version_id"] == v1["version_id"]
        assert v2.get("deduplicated") is True
        assert mock_storage.upload_file.call_count == 1
        assert len(svc.list_versions()) == 1


# ── 7. DeploymentService, ProcessManager redaction & NotificationService ─────


def test_deployment_service_reports_error_when_backend_unreachable(tmp_path):
    ckpt_dir = tmp_path / "ckpt_local"
    ckpt_dir.mkdir()
    svc = DeploymentService()

    with patch("doctune.services.deployment_service.SessionLocal", None), patch(
        "doctune.services.deployment_service.httpx.get",
        side_effect=ConnectionError("connection refused"),
    ):
        res = svc.deploy_checkpoint(str(ckpt_dir), backend_type="llama.cpp", port=19999)

    assert res["status"] == "ERROR"
    assert "unreachable" in res["error"].lower()


def test_redact_command_args_masks_teacher_api_key():
    cmd = [
        "python",
        "-m",
        "doctune.pipeline.prepare_data",
        "--teacher-api-key",
        "sk-super-secret",
        "--api-key=another-secret",
        "--workers",
        "4",
    ]
    redacted = _redact_command_args(cmd)
    assert "sk-super-secret" not in redacted
    assert "another-secret" not in " ".join(redacted)
    assert redacted[4] == "***REDACTED***"
    assert redacted[5] == "--api-key=***REDACTED***"


def test_notification_service_accepts_run_id_and_project_id_kwargs():
    svc = NotificationService()
    svc.webhook_url = None
    svc.slack_url = None
    svc.discord_url = None
    # Must not raise TypeError when invoked with celery_app.py's signature
    asyncio.run(
        svc.notify_job_status(
            run_id="run_123",
            project_id="proj_default",
            job_type="TRAINING_QLORA",
            status="COMPLETED",
            details={"model_id": "Qwen/Qwen2.5-1.5B-Instruct"},
        )
    )
