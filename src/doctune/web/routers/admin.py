"""
web/routers/admin.py
--------------------
FastAPI endpoints for the System Administration dashboard,
settings persistence, credential verification, and path creation.
"""

import copy
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

from doctune.core.http_client import SSRFError, validate_outbound_url
from doctune.services.audit_service import audit_service
from doctune.services.config_service import config_service
from doctune.services.system_service import get_hardware_bounds
from doctune.services.teacher_service import teacher_service
from doctune.web.routers.auth import require_site_admin
from doctune.web.templates_config import templates

router = APIRouter(tags=["admin"], dependencies=[Depends(require_site_admin)])

REDACTED_SENTINEL = "***REDACTED***"

_SECRET_FIELD_PATHS: tuple[tuple[str, ...], ...] = (
    ("auth", "secret_key"),
    ("huggingface", "token"),
    ("data_prep", "qa_generator", "api_key"),
    ("qa_generator", "api_key"),
    ("integrations", "wandb", "api_key"),
    ("wandb", "api_key"),
)


def redact_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of settings with sensitive secret fields redacted."""
    redacted = copy.deepcopy(settings)
    for path in _SECRET_FIELD_PATHS:
        cursor: Any = redacted
        for key in path[:-1]:
            if isinstance(cursor, dict) and key in cursor:
                cursor = cursor[key]
            else:
                cursor = None
                break
        leaf = path[-1]
        if isinstance(cursor, dict) and leaf in cursor:
            val = cursor[leaf]
            if val is not None and str(val).strip() != "":
                cursor[leaf] = REDACTED_SENTINEL
    return redacted


def _strip_redacted_placeholders(payload: dict[str, Any]) -> dict[str, Any]:
    """Remove unchanged redacted placeholders so saving settings does not clobber real secrets."""
    cleaned = copy.deepcopy(payload)
    for path in _SECRET_FIELD_PATHS:
        cursor: Any = cleaned
        for key in path[:-1]:
            if isinstance(cursor, dict) and key in cursor:
                cursor = cursor[key]
            else:
                cursor = None
                break
        leaf = path[-1]
        if isinstance(cursor, dict) and cursor.get(leaf) == REDACTED_SENTINEL:
            del cursor[leaf]
    return cleaned


@router.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    """Render the System Administration page."""
    settings = redact_settings(config_service.get_settings())
    hardware_bounds = get_hardware_bounds()
    presets = teacher_service.get_presets()
    initial_audit_logs = audit_service.list_logs(limit=25)
    return templates.TemplateResponse(
        request=request,
        name="admin.html",
        context={
            "active_page": "admin",
            "page_title": "System Administration & Configuration",
            "settings": settings,
            "hardware_bounds": hardware_bounds,
            "presets": presets,
            "audit_logs": initial_audit_logs,
        },
    )



@router.get("/api/v1/admin/audit-logs")
async def get_audit_logs_api(
    limit: int = 100,
    offset: int = 0,
    action: str | None = None,
    resource_type: str | None = None,
    severity: str | None = None,
):
    """Return paginated operational audit records for compliance and monitoring."""
    logs = audit_service.list_logs(
        limit=limit,
        offset=offset,
        action=action,
        resource_type=resource_type,
        severity=severity,
    )
    return {"status": "success", "count": len(logs), "logs": logs}



@router.get("/api/v1/admin/hardware-bounds")
async def get_hardware_bounds_api():
    """Return physical host boundaries and safe ceilings."""
    return get_hardware_bounds()


@router.get("/api/v1/admin/settings")
async def get_settings_api():
    """Return the active system configuration with secret fields redacted."""
    return redact_settings(config_service.get_settings())


@router.post("/api/v1/admin/settings")
async def save_settings_api(request: Request, payload: dict[str, Any]):
    """Update and persist system configuration."""
    sanitized_payload = _strip_redacted_placeholders(payload)
    success, message, updated = config_service.save_settings(sanitized_payload)
    if not success:
        audit_service.log(
            action="CONFIG_UPDATE",
            resource_type="config",
            resource_id="settings.json",
            request=request,
            status="FAILED",
            details={"error": message, "modified_keys": list(sanitized_payload.keys())},
        )
        raise HTTPException(status_code=400, detail=message)

    audit_service.log(
        action="CONFIG_UPDATE",
        resource_type="config",
        resource_id="settings.json",
        request=request,
        status="SUCCESS",
        details={"modified_keys": list(sanitized_payload.keys())},
    )
    return {"status": "success", "message": message, "settings": redact_settings(updated)}


@router.post("/api/v1/admin/reset")
async def reset_settings_api(request: Request):
    """Reset configuration to factory defaults."""
    restored = config_service.reset_to_defaults()
    audit_service.log(
        action="CONFIG_RESET",
        resource_type="config",
        resource_id="settings.json",
        request=request,
        status="SUCCESS",
        details="Restored factory defaults",
    )
    return {
        "status": "success",
        "message": "Configuration successfully restored to factory defaults.",
        "settings": redact_settings(restored),
    }


@router.get("/api/v1/admin/export")
async def export_settings_api():
    """Download redacted settings.json file."""
    redacted = redact_settings(config_service.get_settings())
    return Response(
        content=json.dumps(redacted, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="fine_tuning_settings.json"'},
    )


@router.post("/api/v1/admin/test-hf")
async def test_hf_token_api(payload: dict[str, str]):
    """Validate a Hugging Face token."""
    token = payload.get("token", "")
    res = config_service.test_hf_token(token)
    return res


@router.post("/api/v1/admin/check-paths")
async def check_paths_api(payload: dict[str, Any] | None = None):
    """Verify and create storage directories."""
    storage_paths = payload.get("storage_paths") if payload else None
    res = config_service.verify_and_create_paths(storage_paths)
    return res


@router.post("/api/v1/admin/test-webhook")
async def test_webhook_api(payload: dict[str, str]):
    """Send test alert to webhook after SSRF validation."""
    url = payload.get("url", "")
    try:
        validate_outbound_url(url)
    except SSRFError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    res = config_service.test_webhook(url)
    return res
