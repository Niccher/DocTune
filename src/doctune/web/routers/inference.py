"""
web/routers/inference.py
------------------------
OpenAI-compatible inference API endpoints (/v1/chat/completions, /v1/models).
Enforces API key authentication and routes requests to llama.cpp (default).
"""

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from doctune.services.config_service import config_service
from doctune.services.inference.manager import inference_manager
from doctune.services.inference_service import inference_service
from doctune.web.routers.auth import get_project_id, require_project_role

logger = logging.getLogger("doctune.web.inference")
router = APIRouter(tags=["Inference API"])


class ChatMessage(BaseModel):
    role: str
    content: str
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="default", description="ID of the model or checkpoint to use")
    messages: list[ChatMessage]
    temperature: float | None = 0.7
    top_p: float | None = 1.0
    n: int | None = 1
    stream: bool | None = False
    max_tokens: int | None = 512
    presence_penalty: float | None = 0.0
    frequency_penalty: float | None = 0.0
    rag: bool | None = Field(default=False, description="Enable Retrieval-Augmented Generation using enterprise documents")
    rag_top_k: int | None = Field(default=3, description="Number of context chunks to retrieve")


def check_api_key_auth(request: Request):
    """Verify API key authentication if required."""
    auth_header = request.headers.get("Authorization")
    auth_cfg = config_service.get_auth_config()
    has_session_user = getattr(request.state, "user", None) is not None

    if auth_header:
        if auth_header.startswith("Bearer dt_live_") or not has_session_user:
            api_key_obj = inference_manager.authenticate_api_key(auth_header)
            if not api_key_obj:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or expired API key. Key format must be 'Bearer dt_live_...'",
                )
            request.state.api_key = api_key_obj
            request.state.project_id = api_key_obj.project_id
    elif auth_cfg.get("require_api_key_for_inference", False) or (
        auth_cfg.get("enabled", False) and not has_session_user
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide 'Authorization: Bearer dt_live_...'",
        )


def _filter_models_for_project(models: list[dict[str, Any]], project_id: str) -> list[dict[str, Any]]:
    """Filter model listings so tenants only see shared base models and their own project checkpoints."""
    checkpoint_projects: dict[str, str | None] = {}
    try:
        from doctune.db.models import Checkpoint
        from doctune.db.session import SessionLocal

        if SessionLocal:
            with SessionLocal() as db:
                for ckpt_id, ckpt_pid in db.query(Checkpoint.id, Checkpoint.project_id).all():
                    checkpoint_projects[ckpt_id] = ckpt_pid or "proj_default"
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not load checkpoint project mapping: %s", exc)

    filtered: list[dict[str, Any]] = []
    for model in models:
        if model.get("owned_by") == "base" or model.get("type") == "base_model":
            filtered.append(model)
            continue

        model_pid = model.get("project_id")
        if model_pid is not None:
            if model_pid == project_id:
                filtered.append(model)
            continue

        model_id = model.get("id")
        if model_id in checkpoint_projects:
            if checkpoint_projects[model_id] == project_id:
                filtered.append(model)
            continue

        # Local filesystem fallback entries belong to proj_default
        if project_id == "proj_default":
            filtered.append(model)

    return filtered


@router.post("/v1/chat/completions")
async def create_chat_completion(payload: ChatCompletionRequest, request: Request):
    """
    OpenAI-compatible chat completion endpoint.
    Supports both standard JSON responses and SSE streaming (stream=True).
    Optionally augments prompt with enterprise document context when rag=True.
    Backed by llama.cpp as the default inference engine.
    """
    check_api_key_auth(request)

    if not payload.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")

    dict_messages = [{"role": m.role, "content": m.content} for m in payload.messages]
    citations = []

    # Augment messages if RAG is requested
    if payload.rag:
        try:
            from doctune.services.rag_service import rag_service
            project_id = getattr(request.state, "project_id", "proj_default")
            dict_messages, citations, _ = rag_service.augment_chat_messages(
                messages=dict_messages,
                project_id=project_id,
                top_k=payload.rag_top_k or 3,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("RAG context augmentation failed or was skipped: %s", e)

    if payload.stream:
        generator = inference_service.stream_completion(
            messages=dict_messages,
            model_name=payload.model,
            temperature=payload.temperature or 0.7,
            max_tokens=payload.max_tokens or 512,
        )
        return StreamingResponse(generator, media_type="text/event-stream")

    completion = await inference_service.generate_completion_async(
        messages=dict_messages,
        model_name=payload.model,
        temperature=payload.temperature or 0.7,
        max_tokens=payload.max_tokens or 512,
    )
    if citations and isinstance(completion, dict):
        completion["citations"] = citations
    return JSONResponse(completion)


@router.get("/v1/models")
async def list_models(request: Request):
    """List available fine-tuned models, checkpoints, and base models scoped to the active project."""
    check_api_key_auth(request)
    project_id = get_project_id(request)
    models = _filter_models_for_project(inference_service.list_available_models(), project_id)
    return JSONResponse({
        "object": "list",
        "data": models,
    })


@router.get("/v1/models/{model_id}")
async def retrieve_model(model_id: str, request: Request):
    """Retrieve details for a specific model ID within the active project."""
    check_api_key_auth(request)
    project_id = get_project_id(request)
    models = _filter_models_for_project(inference_service.list_available_models(), project_id)
    found = next((m for m in models if m.get("id") == model_id), None)
    if not found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' not found.",
        )
    return JSONResponse(found)


@router.get("/api/v1/inference/engine-health")
async def get_engine_health(request: Request):
    """Expose live status of llama.cpp, Ollama, and PyTorch backends."""
    health = await inference_manager.get_system_health()
    return JSONResponse(health)


@router.post("/api/v1/inference/deploy", response_class=JSONResponse)
async def deploy_model_endpoint(
    request: Request,
    _role=Depends(require_project_role("operator")),  # noqa: B008
):
    """Deploy a model or run checkpoint to active inference engine."""
    body = await request.json()
    run_id = body.get("run_id") or body.get("checkpoint_id")
    if not run_id:
        raise HTTPException(status_code=400, detail="run_id or checkpoint_id required")

    from doctune.core.paths import RUNS_DIR, safe_resolve
    from doctune.services.deployment_service import deployment_service

    try:
        run_path = safe_resolve(RUNS_DIR, str(run_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid run_id: {exc}") from exc

    target_id = str(run_path) if run_path.exists() else str(run_id)

    try:
        dep = deployment_service.deploy_checkpoint(target_id, backend_type="llama.cpp")
        return JSONResponse({"status": "success", "deployment": dep})
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)

