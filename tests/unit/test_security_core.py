"""
Unit tests for core security primitives, HTTP/middleware hardening,
router protections, and UI XSS escaping.
"""

from __future__ import annotations

import json
import socket
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from doctune.core.http_client import SSRFError, _NoRedirectHandler, validate_outbound_url
from doctune.core.paths import WEB_ROOT, safe_resolve
from doctune.core.security import TenantContext, require_tenant_context, scoped_query
from doctune.web.main import app
from doctune.web.routers import admin as admin_router
from doctune.web.routers import auth as auth_router

# ── 1. Path Traversal Guard (safe_resolve) ───────────────────────────────────


class TestSafeResolve:
    def test_resolves_valid_nested_path(self, tmp_path: Path):
        resolved = safe_resolve(tmp_path, "runs", "run_123", "config.json")
        assert resolved == (tmp_path / "runs" / "run_123" / "config.json").resolve()
        assert resolved.is_relative_to(tmp_path.resolve())

    @pytest.mark.parametrize(
        "bad_part",
        [
            "../etc/passwd",
            "sub/../../escape",
            "..\\windows\\system32",
            "/etc/passwd",
            "\\server\\share",
            "C:\\Windows\\win.ini",
            "bad\x00name",
            "",
        ],
    )
    def test_rejects_traversal_and_absolute_paths(self, tmp_path: Path, bad_part: str):
        with pytest.raises(ValueError):
            safe_resolve(tmp_path, bad_part)

    def test_pattern_enforcement(self, tmp_path: Path):
        ok = safe_resolve(tmp_path, "run_001-abc", pattern=r"^[a-zA-Z0-9_-]+$")
        assert ok == (tmp_path / "run_001-abc").resolve()
        with pytest.raises(ValueError):
            safe_resolve(tmp_path, "run/001", pattern=r"^[a-zA-Z0-9_-]+$")

    def test_rejects_escaping_symlink(self, tmp_path: Path):
        outside = tmp_path.parent / "outside_target.txt"
        outside.write_text("secret", encoding="utf-8")
        link = tmp_path / "escape_link"
        link.symlink_to(outside)
        try:
            with pytest.raises(ValueError):
                safe_resolve(tmp_path, "escape_link")
        finally:
            outside.unlink(missing_ok=True)


# ── 2. SSRF Guard (validate_outbound_url & redirect blocker) ─────────────────


class TestSSRFGuard:
    def test_allows_public_ip_resolution(self):
        fake_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        with patch("doctune.core.http_client.socket.getaddrinfo", return_value=fake_dns):
            assert validate_outbound_url("https://example.com/hook") == "https://example.com/hook"

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:8080/internal",
            "http://10.0.0.5/admin",
            "http://192.168.1.10/metrics",
            "http://172.16.0.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://[::1]:8000/",
            "http://[::ffff:127.0.0.1]/",
            "file:///etc/passwd",
            "ftp://example.com/file",
        ],
    )
    def test_blocks_internal_metadata_and_bad_schemes(self, url: str, monkeypatch):
        monkeypatch.delenv("DOCTUNE_ALLOW_LOCAL_URLS", raising=False)
        monkeypatch.delenv("DOCTUNE_SSRF_ALLOWLIST", raising=False)
        with pytest.raises(SSRFError):
            validate_outbound_url(url)

    def test_blocks_dns_resolving_to_private_ip(self, monkeypatch):
        monkeypatch.delenv("DOCTUNE_ALLOW_LOCAL_URLS", raising=False)
        fake_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 80))]
        with (
            patch("doctune.core.http_client.socket.getaddrinfo", return_value=fake_dns),
            pytest.raises(SSRFError),
        ):
            validate_outbound_url("http://rebind.example.com/hook")

    def test_allows_local_when_env_allowlisted_but_still_blocks_metadata(self, monkeypatch):
        monkeypatch.setenv("DOCTUNE_ALLOW_LOCAL_URLS", "1")
        assert validate_outbound_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1"
        with pytest.raises(SSRFError):
            validate_outbound_url("http://169.254.169.254/latest/meta-data/")

    def test_allows_explicit_allowlist_entry(self, monkeypatch):
        monkeypatch.delenv("DOCTUNE_ALLOW_LOCAL_URLS", raising=False)
        assert (
            validate_outbound_url("http://127.0.0.1:11434/v1", allowlist=["127.0.0.1"])
            == "http://127.0.0.1:11434/v1"
        )

    def test_no_redirect_handler_blocks_blind_redirects(self):
        handler = _NoRedirectHandler()
        req = urllib.request.Request("https://example.com/")
        with pytest.raises(SSRFError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/")


# ── 3. TenantContext & scoped_query ──────────────────────────────────────────


class TestTenantContext:
    def test_scoped_query_applies_project_filter(self):
        class FakeModel:
            project_id = "col"

        mock_query = MagicMock()
        mock_db = MagicMock()
        mock_db.query.return_value = mock_query

        scoped_query(mock_db, FakeModel, "proj_alpha")
        mock_db.query.assert_called_once_with(FakeModel)
        mock_query.filter.assert_called_once()

    @pytest.mark.asyncio
    async def test_require_tenant_context_enforces_membership_and_role(self):
        dep = require_tenant_context("operator")
        user = SimpleNamespace(id=7, username="alice", role="user", is_active=True)
        req = SimpleNamespace(
            state=SimpleNamespace(user=user, project_id="proj_secret"),
            headers={},
            query_params={},
            cookies={},
        )

        with (
            patch("doctune.core.security.config_service.get_auth_config", return_value={"enabled": True}),
            patch("doctune.core.security.auth_service.get_user_project_role", return_value="viewer"),
        ):
            with pytest.raises(Exception) as exc_info:
                await dep(req)
            assert getattr(exc_info.value, "status_code", None) == 403

        with (
            patch("doctune.core.security.config_service.get_auth_config", return_value={"enabled": True}),
            patch("doctune.core.security.auth_service.get_user_project_role", return_value="operator"),
        ):
            ctx = await dep(req)
            assert isinstance(ctx, TenantContext)
            assert ctx.project_id == "proj_secret"
            assert ctx.role == "operator"
            assert ctx.has_role("viewer")
            assert ctx.has_role("operator")
            assert not ctx.has_role("admin")


# ── 4. Middleware, CSRF, Security Headers, Healthz, Auth, Admin, Inference ───


class TestWebSecurityHardening:
    def setup_method(self):
        auth_router._LOGIN_ATTEMPTS.clear()

    def test_csrf_rejects_missing_csrf_cookie_on_cookie_auth_post(self):
        client = TestClient(app)
        user = SimpleNamespace(id=1, username="admin", email="a@b.c", full_name="Admin", role="admin", is_active=True)
        with (
            patch("doctune.web.main.auth_service.verify_session_token", return_value=1),
            patch("doctune.web.main.auth_service.get_user_by_id", return_value=user),
            patch("doctune.web.main.config_service.get_auth_config", return_value={"enabled": True}),
        ):
            # Cookie session present, doctune_csrf cookie MISSING -> must reject with 403
            resp = client.post(
                "/api/v1/projects/switch",
                json={"project_id": "proj_default"},
                cookies={"doctune_session": "sess_1.secret"},
            )
            assert resp.status_code == 403
            assert "CSRF" in resp.json()["message"]

    def test_security_headers_attached_and_hsts_on_https(self):
        client = TestClient(app)
        resp = client.get("/health", headers={"X-Forwarded-Proto": "https"})
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert "default-src 'self'" in resp.headers.get("Content-Security-Policy", "")
        assert "max-age=31536000" in resp.headers.get("Strict-Transport-Security", "")

    def test_healthz_does_not_leak_raw_exception_strings(self):
        client = TestClient(app)
        with (
            patch("doctune.web.main.SessionLocal", side_effect=RuntimeError("pg_password_leak_123")),
            patch("doctune.services.inference.manager.inference_manager.get_system_health", side_effect=RuntimeError("internal_stack_secret")),
        ):
            resp = client.get("/healthz")
            assert resp.status_code == 503
            body_text = resp.text
            assert "pg_password_leak_123" not in body_text
            assert "internal_stack_secret" not in body_text
            data = resp.json()
            assert data["components"]["database"] == {"status": "down"}
            assert "error" not in data["components"]["database"]
            assert "error" not in data["components"]["inference"]

    def test_project_membership_enforced_in_middleware(self):
        client = TestClient(app)
        user = SimpleNamespace(id=42, username="bob", email="bob@example.com", full_name="Bob", role="user", is_active=True)
        with (
            patch("doctune.web.main.auth_service.verify_session_token", return_value=42),
            patch("doctune.web.main.auth_service.get_user_by_id", return_value=user),
            patch("doctune.web.main.config_service.get_auth_config", return_value={"enabled": True}),
            patch("doctune.web.main.auth_service.get_user_project_role", return_value=None),
        ):
            resp = client.get(
                "/api/v1/projects",
                headers={"X-Project-Id": "proj_other_tenant"},
                cookies={"doctune_session": "sess_bob.tok"},
            )
            assert resp.status_code == 403

    def test_forgot_password_never_leaks_reset_token_in_http_response(self, monkeypatch):
        monkeypatch.setenv("DOCTUNE_ENV", "development")
        client = TestClient(app)
        with (
            patch("doctune.web.routers.auth.auth_service.generate_reset_token", return_value=(True, "secret_tok_999", "Reset instructions sent.")),
            patch("doctune.web.routers.auth.audit_service.log"),
        ):
            resp = client.post("/api/v1/auth/forgot-password", json={"email": "alice@example.com"})
            assert resp.status_code == 200
            payload = resp.json()
            assert "dev_reset_token" not in payload
            assert "dev_reset_link" not in payload
            assert "secret_tok_999" not in resp.text

    def test_login_success_clears_account_key_only_not_ip_wide_counter(self):
        client = TestClient(app)
        user = SimpleNamespace(id=5, username="alice", email="alice@example.com", full_name="Alice", role="user", is_active=True)

        # Simulate prior failed attempts from the same IP against another account
        auth_router._LOGIN_ATTEMPTS["testclient"] = [9999999999.0, 9999999999.0]
        auth_router._LOGIN_ATTEMPTS["testclient:alice"] = [9999999999.0]

        with (
            patch("doctune.web.routers.auth.auth_service.authenticate", return_value=(True, user, "ok")),
            patch("doctune.web.routers.auth.auth_service.create_session_token", return_value="sess_5.abc"),
            patch("doctune.web.routers.auth.audit_service.log"),
        ):
            resp = client.post("/api/v1/auth/login", json={"username": "alice", "password": "good"})
            assert resp.status_code == 200
            assert "testclient:alice" not in auth_router._LOGIN_ATTEMPTS
            assert len(auth_router._LOGIN_ATTEMPTS.get("testclient", [])) == 2

    def test_admin_settings_and_export_redact_secrets(self):
        client = TestClient(app)
        admin_user = SimpleNamespace(id=1, username="admin", email="admin@local", full_name="Admin", role="admin", is_active=True)
        sample_settings = {
            "server": {"app_name": "DocTune Studio"},
            "auth": {"enabled": True, "secret_key": "super-secret-jwt-key"},
            "huggingface": {"token": "hf_live_secret_token"},
            "data_prep": {"qa_generator": {"api_key": "sk-teacher-secret"}},
            "integrations": {"wandb": {"api_key": "wandb-secret-key"}},
        }
        with (
            patch("doctune.web.main.auth_service.verify_session_token", return_value=1),
            patch("doctune.web.main.auth_service.get_user_by_id", return_value=admin_user),
            patch("doctune.web.main.config_service.get_auth_config", return_value={"enabled": True}),
            patch("doctune.web.routers.auth.config_service.get_auth_config", return_value={"enabled": True}),
            patch("doctune.web.routers.admin.config_service.get_settings", return_value=sample_settings),
        ):
            headers = {"Authorization": "Bearer sess_admin.tok"}
            res_get = client.get("/api/v1/admin/settings", headers=headers)
            assert res_get.status_code == 200
            data = res_get.json()
            assert data["auth"]["secret_key"] == admin_router.REDACTED_SENTINEL
            assert data["huggingface"]["token"] == admin_router.REDACTED_SENTINEL
            assert data["data_prep"]["qa_generator"]["api_key"] == admin_router.REDACTED_SENTINEL
            assert data["integrations"]["wandb"]["api_key"] == admin_router.REDACTED_SENTINEL
            assert "super-secret-jwt-key" not in res_get.text
            assert "hf_live_secret_token" not in res_get.text

            res_export = client.get("/api/v1/admin/export", headers=headers)
            assert res_export.status_code == 200
            exported = json.loads(res_export.text)
            assert exported["auth"]["secret_key"] == admin_router.REDACTED_SENTINEL
            assert exported["huggingface"]["token"] == admin_router.REDACTED_SENTINEL
            assert exported["data_prep"]["qa_generator"]["api_key"] == admin_router.REDACTED_SENTINEL
            assert exported["integrations"]["wandb"]["api_key"] == admin_router.REDACTED_SENTINEL

    def test_v1_models_supports_dt_live_api_key_and_filters_by_project(self):
        client = TestClient(app)
        api_key = SimpleNamespace(id="key_1", project_id="proj_alpha")
        all_models = [
            {"id": "base-llama", "owned_by": "base", "type": "base_model"},
            {"id": "ckpt_alpha", "owned_by": "doctune", "project_id": "proj_alpha"},
            {"id": "ckpt_beta", "owned_by": "doctune", "project_id": "proj_beta"},
        ]
        with (
            patch("doctune.web.main.config_service.get_auth_config", return_value={"enabled": True}),
            patch("doctune.web.routers.inference.config_service.get_auth_config", return_value={"enabled": True, "require_api_key_for_inference": True}),
            patch("doctune.web.routers.inference.inference_manager.authenticate_api_key", return_value=api_key),
            patch("doctune.web.routers.inference.inference_service.list_available_models", return_value=all_models),
        ):
            res = client.get("/v1/models", headers={"Authorization": "Bearer dt_live_validkey"})
            assert res.status_code == 200
            ids = [m["id"] for m in res.json()["data"]]
            assert "base-llama" in ids
            assert "ckpt_alpha" in ids
            assert "ckpt_beta" not in ids

            # Cross-tenant model retrieval returns 404
            res_other = client.get("/v1/models/ckpt_beta", headers={"Authorization": "Bearer dt_live_validkey"})
            assert res_other.status_code == 404


# ── 5. Template XSS Escaping & UI Hardening Checks ───────────────────────────


class TestTemplateHardening:
    def test_base_html_defines_escape_html_and_removes_hardcoded_operator(self):
        base_html = (WEB_ROOT / "templates" / "base.html").read_text(encoding="utf-8")
        assert "function escapeHtml(" in base_html
        assert "window.escapeHtml = escapeHtml" in base_html
        assert "Niccher" not in base_html
        assert "globalSystemWarningBanner" in base_html

    def test_admin_audit_log_viewer_uses_escape_html(self):
        admin_html = (WEB_ROOT / "templates" / "admin.html").read_text(encoding="utf-8")
        assert "const safeActorName = escapeHtml(" in admin_html
        assert "const safeEndpoint = escapeHtml(" in admin_html
        assert "const safeDetails = escapeHtml(" in admin_html
        assert "const safeResourceId = escapeHtml(" in admin_html

    def test_playground_data_prep_and_models_templates_escape_dynamic_html(self):
        playground_html = (WEB_ROOT / "templates" / "playground.html").read_text(encoding="utf-8")
        assert "escapeHtml(c.snippet)" in playground_html
        assert "escapeHtml(c.document_name)" in playground_html

        data_prep_html = (WEB_ROOT / "templates" / "data_prep.html").read_text(encoding="utf-8")
        assert "escapeHtml(e.text)" in data_prep_html
        assert "escapeHtml(f.file)" in data_prep_html

        models_html = (WEB_ROOT / "templates" / "models.html").read_text(encoding="utf-8")
        assert "escapeHtml(m.id" in models_html
        assert "data-model-id=" in models_html
        assert "onclick=\"setDefaultModel(" not in models_html
        assert "onclick=\"downloadModel(" not in models_html


# ── 6. Production Secret Validation & Multi-Tenant RAG Isolation ─────────────


class TestProductionHardeningAndMultiTenancy:
    def test_production_rejects_env_example_change_me_and_short_secrets(self, monkeypatch):
        from doctune.services.auth_service import AuthService

        monkeypatch.setenv("DOCTUNE_ENV", "production")
        monkeypatch.setenv("SECRET_KEY", "CHANGE_ME_GENERATE_WITH_OPENSSL_RAND_HEX_24")
        with pytest.raises(RuntimeError, match="CRITICAL SECURITY CONFIGURATION ERROR"):
            AuthService().validate_startup_security()

        monkeypatch.setenv("SECRET_KEY", "too_short_123")
        with pytest.raises(RuntimeError, match="CRITICAL SECURITY CONFIGURATION ERROR"):
            AuthService().validate_startup_security()

    def test_production_accepts_structured_dynamic_container_secret(self, monkeypatch):
        from doctune.services.auth_service import AuthService

        monkeypatch.setenv("DOCTUNE_ENV", "production")
        monkeypatch.setenv("SECRET_KEY", "doctune_web_2026_12_12_" + "a1b2c3d4" * 6)
        svc = AuthService()
        assert svc.get_secret_key().startswith("doctune_web_2026_12_12_")

    def test_rag_index_status_isolates_document_counts_per_project(self, tmp_path, monkeypatch):
        import doctune.services.rag_service as rag_mod

        raw_root = tmp_path / "raw_documents"
        raw_root.mkdir(parents=True)
        (raw_root / "default_doc.txt").write_text("default tenant doc", encoding="utf-8")
        alpha_dir = raw_root / "proj_alpha"
        alpha_dir.mkdir(parents=True)
        (alpha_dir / "alpha_secret.pdf").write_text("alpha tenant doc", encoding="utf-8")
        (alpha_dir / "alpha_notes.md").write_text("alpha notes", encoding="utf-8")
        beta_dir = raw_root / "proj_beta"
        beta_dir.mkdir(parents=True)

        monkeypatch.setattr(rag_mod, "RAW_DOCS_DIR", raw_root)
        monkeypatch.setattr(rag_mod, "SessionLocal", None)

        svc = rag_mod.RAGService()
        with patch.object(svc.store, "get_stats", return_value={"total_chunks": 0, "collection_name": "test"}):
            assert svc.get_index_status("proj_default")["total_documents_on_disk"] == 1
            assert svc.get_index_status("proj_alpha")["total_documents_on_disk"] == 2
            assert svc.get_index_status("proj_beta")["total_documents_on_disk"] == 0
