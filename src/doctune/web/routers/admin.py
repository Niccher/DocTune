"""
web/routers/admin.py
--------------------
FastAPI endpoints for the System Administration dashboard,
settings persistence, credential verification, and path creation.
"""

from pathlib import Path
from typing import Dict, Any
from fastapi import APIRouter, Request, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse

from doctune.pipeline.common import PROJECT_ROOT, CONFIG_FILE
from doctune.services.config_service import config_service
from doctune.services.system_service import get_hardware_bounds
from doctune.services.teacher_service import teacher_service
from doctune.services.audit_service import audit_service
from doctune.web.templates_config import templates
from doctune.web.routers.auth import require_site_admin

router = APIRouter(tags=["admin"], dependencies=[Depends(require_site_admin)])



@router.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    """Render the System Administration page."""
    settings = config_service.get_settings()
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
    action: str = None,
    resource_type: str = None,
    severity: str = None,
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
    """Return the active system configuration."""
    return config_service.get_settings()


@router.post("/api/v1/admin/settings")
async def save_settings_api(request: Request, payload: Dict[str, Any]):
    """Update and persist system configuration."""
    success, message, updated = config_service.save_settings(payload)
    if not success:
        audit_service.log(
            action="CONFIG_UPDATE",
            resource_type="config",
            resource_id="settings.json",
            request=request,
            status="FAILED",
            details={"error": message, "modified_keys": list(payload.keys())},
        )
        raise HTTPException(status_code=400, detail=message)

    audit_service.log(
        action="CONFIG_UPDATE",
        resource_type="config",
        resource_id="settings.json",
        request=request,
        status="SUCCESS",
        details={"modified_keys": list(payload.keys())},
    )
    return {"status": "success", "message": message, "settings": updated}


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
        "settings": restored,
    }


@router.get("/api/v1/admin/export")
async def export_settings_api():
    """Download settings.json file."""
    if not CONFIG_FILE.exists():
        config_service.reset_to_defaults()
    return FileResponse(
        path=str(CONFIG_FILE),
        filename="fine_tuning_settings.json",
        media_type="application/json",
    )


@router.post("/api/v1/admin/test-hf")
async def test_hf_token_api(payload: Dict[str, str]):
    """Validate a Hugging Face token."""
    token = payload.get("token", "")
    res = config_service.test_hf_token(token)
    return res


@router.post("/api/v1/admin/check-paths")
async def check_paths_api(payload: Dict[str, Any] = None):
    """Verify and create storage directories."""
    storage_paths = payload.get("storage_paths") if payload else None
    res = config_service.verify_and_create_paths(storage_paths)
    return res


@router.post("/api/v1/admin/test-webhook")
async def test_webhook_api(payload: Dict[str, str]):
    """Send test alert to webhook."""
    url = payload.get("url", "")
    res = config_service.test_webhook(url)
    return res
