"""
web/routers/training.py
-----------------------
Training studio route: hyperparameter configuration, start/abort triggers,
and WebSocket endpoint for live log streaming and loss graphs.
"""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Optional
from pathlib import Path
from fastapi import APIRouter, Request, Form, Query, WebSocket, WebSocketDisconnect, Depends
from fastapi.responses import HTMLResponse, JSONResponse

from doctune.pipeline.common import PROJECT_ROOT, Config, get_run_artifacts_dir, ARTIFACTS_ROOT
from doctune.core.ids import generate_run_id, generate_job_id
from doctune.web.state import state, JobType, JobStatus
from doctune.services.process_manager import process_mgr
from doctune.services.queue_manager import queue_manager
from doctune.services.sweep_service import sweep_service
from doctune.services.dataset_version_service import dataset_version_service
from doctune.services.audit_service import audit_service
from doctune.services.hf_model_service import hf_model_service
from doctune.services.config_service import config_service
from doctune.services.auth_service import auth_service
from doctune.web.templates_config import templates
from doctune.worker.celery_app import is_celery_available, HAS_CELERY, app as celery_app
from doctune.web.routers.auth import require_project_role, get_project_id

logger = logging.getLogger("doctune.training")
router = APIRouter()


@router.get("/training", response_class=HTMLResponse)
async def training_view(request: Request, model_id: Optional[str] = Query(None)):
    from doctune.pipeline.common import DEFAULT_JSONL
    cfg = Config.load()
    cfg_dict = cfg.to_dict()
    if model_id and model_id.strip():
        cfg_dict["model_id"] = model_id.strip()

    qa_pairs_count = 0
    if DEFAULT_JSONL.exists():
        try:
            with open(DEFAULT_JSONL, "r", encoding="utf-8") as f:
                qa_pairs_count = sum(1 for line in f if line.strip())
        except Exception:
            qa_pairs_count = 0

    from doctune.pipeline.hardware import get_hardware_profile
    hw_profile = get_hardware_profile()

    return templates.TemplateResponse(
        request=request,
        name="training.html",
        context={
            "page_title": "Training Studio",
            "active_page": "training",
            "config": cfg_dict,
            "active_job": state.active_job.to_dict() if state.active_job else None,
            "loss_history": state.loss_history,
            "queued_jobs": queue_manager.get_queue(),
            "resumable_checkpoints": queue_manager.discover_resumable_checkpoints(),
            "dataset_versions": dataset_version_service.list_versions(),
            "active_dataset_version": dataset_version_service.get_active_version(),
            "downloaded_models": hf_model_service.list_downloaded_models(),
            "curated_models": hf_model_service.list_curated_models(),
            "qa_pairs_count": qa_pairs_count,
            "hardware": hw_profile.to_dict(),
        },
    )


@router.get("/api/v1/models/downloaded")
async def get_downloaded_models_api():
    """Return all locally downloaded Hugging Face and project models."""
    return JSONResponse({
        "status": "success",
        "models": hf_model_service.list_downloaded_models(),
    })


@router.post("/api/v1/training/start")
async def start_training(
    request: Request,
    method: str = Form("qlora"),
    model_id: str = Form("meta-llama/Meta-Llama-3-8B-Instruct"),
    epochs: int = Form(3),
    batch_size: int = Form(2),
    grad_accum: int = Form(8),
    lora_r: int = Form(16),
    lora_alpha: int = Form(32),
    lora_dropout: float = Form(0.05),
    learning_rate: float = Form(0.0002),
    max_seq_length: int = Form(1024),
    resume_checkpoint: Optional[str] = Form(None),
    dataset_version: Optional[str] = Form(None),
    _role=Depends(require_project_role("operator")),
):
    # Enforce safe parameter boundaries
    epochs = max(1, min(int(epochs), 50))
    batch_size = max(1, min(int(batch_size), 32))
    grad_accum = max(1, min(int(grad_accum), 64))
    lora_r = max(2, min(int(lora_r), 256))
    lora_alpha = max(2, min(int(lora_alpha), 512))
    lora_dropout = max(0.0, min(float(lora_dropout), 0.50))
    learning_rate = max(1e-7, min(float(learning_rate), 0.1))
    max_seq_length = max(128, min(int(max_seq_length), 8192))

    cfg = Config(
        model_id=model_id,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        learning_rate_lora=learning_rate,
        max_seq_length=max_seq_length,
    )

    project_id = getattr(request.state, "project_id", "proj_default")
    user = getattr(request.state, "user", None)
    user_id = user.id if (user and isinstance(getattr(user, "id", None), int)) else None

    # Lineage: Resolve custom dataset version if specified
    ds_entry = None
    if dataset_version and dataset_version.strip():
        ds_entry = dataset_version_service.get_version(dataset_version.strip())
        if ds_entry and Path(ds_entry["path"]).exists():
            cfg.dataset_path = Path(ds_entry["path"])
            cfg.dataset_version_id = ds_entry.get("version_tag")
            cfg.dataset_sha256 = ds_entry.get("sha256")

    # Proactive Validation 1: Hardware compatibility check
    from doctune.pipeline.hardware import get_hardware_profile
    hw = get_hardware_profile()
    if method.lower() in ("qlora", "sft-qlora") and not hw.bnb_ok and hw.device != "cuda":
        return JSONResponse(
            {
                "status": "error",
                "error_code": "GPU_REQUIRED_FOR_QLORA",
                "message": (
                    f"Hardware Incompatible: QLoRA (4-bit) requires an NVIDIA GPU with bitsandbytes. "
                    f"Your server environment is running on {hw.device_name} ({hw.device}). "
                    f"Please switch fine-tuning method to LoRA (16-bit) or attach an NVIDIA GPU before running QLoRA."
                ),
            },
            status_code=400,
        )

    # Proactive Validation 2: Ensure training dataset exists and is non-empty before launching run
    ds_path = Path(cfg.dataset_path) if cfg.dataset_path else None
    if ds_path and (not ds_path.exists() or ds_path.stat().st_size == 0):
        try:
            from doctune.services.storage_service import storage_service
            if storage_service.is_s3_enabled():
                s3_key = (ds_entry.get("s3_key") if ds_entry else None) or "datasets/private_docs.jsonl"
                storage_service.download_file(storage_service.bucket_datasets, s3_key, ds_path)
        except Exception as dl_err:
            logger.debug("Could not pull dataset from S3: %s", dl_err)

    if not ds_path or not ds_path.exists() or ds_path.stat().st_size == 0:
        return JSONResponse(
            {
                "status": "error",
                "message": (
                    f"Training dataset '{ds_path or 'data/private_docs.jsonl'}' not found or empty. "
                    "Please go to Data Prep Studio (/data-prep) to generate synthetic Q&A data or upload raw documents first."
                ),
            },
            status_code=400,
        )

    # Proactive Validation 3: Ensure batch size does not exceed dataset sample count
    try:
        with open(ds_path, "r", encoding="utf-8") as f:
            total_ds_samples = sum(1 for line in f if line.strip())
        if total_ds_samples > 0 and batch_size > total_ds_samples:
            return JSONResponse(
                {
                    "status": "error",
                    "error_code": "BATCH_SIZE_EXCEEDS_DATASET",
                    "message": (
                        f"Batch Size Incompatible: Selected batch size ({batch_size}) exceeds "
                        f"total dataset samples ({total_ds_samples} pairs). Please set batch size to 1 or 2, "
                        f"or generate more training samples in Data Prep Studio."
                    ),
                },
                status_code=400,
            )
    except Exception as count_err:
        logger.debug("Failed counting dataset samples: %s", count_err)

    # Generate collision-resistant run ID and isolated artifact workspace
    run_id = generate_run_id(method)
    run_dir = get_run_artifacts_dir(run_id)
    cfg.run_id = run_id
    cfg.output_dir = run_dir

    # Save run config inside isolated run artifact tree
    run_cfg_path = run_dir / "config.json"
    with open(run_cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    method_map = {
        "qlora": (JobType.TRAINING_QLORA, "doctune.pipeline.train_qlora"),
        "lora": (JobType.TRAINING_LORA, "doctune.pipeline.train_lora"),
        "fft": (JobType.TRAINING_FFT, "doctune.pipeline.train_fft"),
    }
    job_type, script_module = method_map.get(method.lower(), (JobType.TRAINING_QLORA, "doctune.pipeline.train_qlora"))

    mode = "celery" if (is_celery_available() and celery_app) else "subprocess"

    job_spec = {
        "job_id": generate_job_id(method),
        "run_id": run_id,
        "display_name": f"{model_id.split('/')[-1]}-{method.upper()}",
        "project_id": project_id,
        "user_id": user_id,
        "job_type": job_type.value,
        "method": method.lower(),
        "model_id": model_id,
        "config": cfg.to_dict(),
        "config_file": str(run_cfg_path),
        "artifacts_root": str(ARTIFACTS_ROOT),
        "output_dir": str(run_dir),
        "resume_checkpoint": resume_checkpoint,
        "dataset_version_id": ds_entry.get("version_tag") if ds_entry else None,
        "dataset_sha256": ds_entry.get("sha256") if ds_entry else None,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "mode": mode,
    }

    # Enforce project queue quota (Finding I-07)
    active_project_jobs = len([j for j in queue_manager.list_queue() if j.get("project_id") == project_id])
    if active_project_jobs >= 20:
        return JSONResponse(
            {"status": "error", "message": "Project quota exceeded: maximum 20 queued training jobs allowed per project."},
            status_code=429,
        )

    # If another job is currently active, enqueue in database-backed FIFO queue
    if state.active_job is not None:
        res = queue_manager.enqueue(job_spec, project_id=project_id, user_id=user_id)
        if res.get("status") == "error":
            return JSONResponse({"status": "error", "message": res.get("message")}, status_code=500)

        audit_service.log(
            action="RUN_START",
            resource_type="run",
            resource_id=run_id,
            request=request,
            status="QUEUED",
            actor_user_id=str(user_id) if user_id else None,
            details={"method": method, "model_id": model_id, "position": res["position"], "epochs": epochs, "lr": learning_rate},
        )
        return JSONResponse({
            "status": "queued",
            "message": f"Job queued at position #{res['position']}",
            "job_id": run_id,
            "position": res["position"],
        })

    # Record Run in DB (strictly fail with 500 if database persistence fails - B-07)
    try:
        from doctune.db.session import SessionLocal
        from doctune.db.models import Run, Job
        if SessionLocal:
            db = SessionLocal()
            new_run = Run(
                id=run_id,
                project_id=project_id,
                created_by=user_id,
                job_type=job_type.value,
                model_id=model_id,
                method=method.upper(),
                dataset_path=str(cfg.dataset_path),
                dataset_version=ds_entry.get("version_tag") if ds_entry else None,
                dataset_hash=ds_entry.get("sha256") if ds_entry else None,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                status="RUNNING",
                config_json=cfg.to_dict(),
                mode=mode,
            )
            db.add(new_run)

            new_job = Job(
                id=job_spec["job_id"],
                project_id=project_id,
                owner_id=user_id,
                run_id=run_id,
                type=job_type.value,
                status="RUNNING",
                spec_json=job_spec,
                started_at=datetime.now(timezone.utc) if "datetime" in globals() else None,
            )
            from doctune.db.models import now_utc
            new_job.started_at = now_utc()
            new_job.heartbeat_at = now_utc()
            db.add(new_job)

            db.commit()
            db.close()
    except Exception as e:
        if "db" in locals() and db:
            try:
                db.rollback()
                db.close()
            except Exception:
                pass
        logger.error("Failed persisting run to database: %s", e)
        return JSONResponse(
            {"status": "error", "message": f"Database failure persisting run record: {str(e)}"},
            status_code=500,
        )

    audit_service.log(
        action="RUN_START",
        resource_type="run",
        resource_id=run_id,
        request=request,
        status="RUNNING",
        actor_user_id=str(user_id) if user_id else None,
        details={"method": method, "model_id": model_id, "mode": mode, "epochs": epochs, "lr": learning_rate},
    )

    # Launch immediately via Celery or Subprocess
    if mode == "celery" and celery_app:
        job = state.set_job(
            job_type=job_type,
            metadata={
                "method": method,
                "model_id": model_id,
                "run_id": run_id,
                "mode": "celery",
                "config_file": str(run_cfg_path),
                "resume_checkpoint": resume_checkpoint,
            },
        )
        await state.add_log(f"--- [DISPATCH] Job {run_id} ({job_type.value}) dispatched to Celery ---")
        celery_task = celery_app.send_task(
            "doctune.worker.celery_app.task_train_model",
            args=[run_id, method, model_id, cfg.to_dict()],
            queue="training_queue",
        )
        job.metadata["celery_task_id"] = celery_task.id
        return JSONResponse({"status": "started", "job_id": run_id})

    # Subprocess execution
    args = ["--config-json", str(run_cfg_path)]
    if resume_checkpoint and resume_checkpoint.strip():
        args.extend(["--resume-from-checkpoint", str(resume_checkpoint.strip())])

    await process_mgr.run_pipeline_script(
        job_type=job_type,
        script_module=script_module,
        args=args,
        cwd=PROJECT_ROOT,
        metadata={
            "method": method,
            "model_id": model_id,
            "run_id": run_id,
            "mode": "subprocess",
            "config_file": str(run_cfg_path),
            "resume_checkpoint": resume_checkpoint,
        },
    )

    job_id = state.active_job.job_id if state.active_job else run_id
    return JSONResponse({"status": "started", "job_id": job_id})



@router.get("/api/v1/training/queue", response_class=JSONResponse)
async def get_training_queue_api():
    """Return all currently queued training jobs."""
    return {"status": "success", "queue": queue_manager.get_queue()}


@router.delete("/api/v1/training/queue/{run_id}", response_class=JSONResponse)
async def remove_queued_job_api(request: Request, run_id: str, _role=Depends(require_project_role("operator"))):
    """Remove a job from the training queue."""
    removed = queue_manager.remove(run_id)
    audit_service.log(
        action="QUEUE_CANCEL",
        resource_type="queue_job",
        resource_id=run_id,
        request=request,
        status="SUCCESS" if removed else "FAILED",
    )
    if removed:
        return {"status": "success", "message": f"Job {run_id} removed from queue"}
    return JSONResponse({"status": "error", "message": f"Job {run_id} not found in queue"}, status_code=404)


@router.get("/api/v1/training/checkpoints/resumable", response_class=JSONResponse)
async def list_resumable_checkpoints_api():
    """Return list of existing checkpoint directories that can be resumed."""
    checkpoints = queue_manager.discover_resumable_checkpoints()
    return {"status": "success", "checkpoints": checkpoints}


@router.post("/api/v1/training/sweeps/generate", response_class=JSONResponse)
async def generate_sweep_api(request: Request, _role=Depends(require_project_role("operator"))):
    """Generate and queue a combinatorial hyperparameter sweep matrix."""
    body = {}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = dict(form)

    model_id = body.get("model_id", "meta-llama/Meta-Llama-3-8B-Instruct")
    method = body.get("method", "qlora")

    # Parse comma-separated or list values
    def parse_float_list(val, default):
        if not val:
            return default
        if isinstance(val, list):
            return [float(x) for x in val]
        return [float(x.strip()) for x in str(val).split(",") if x.strip()]

    def parse_int_list(val, default):
        if not val:
            return default
        if isinstance(val, list):
            return [int(x) for x in val]
        return [int(x.strip()) for x in str(val).split(",") if x.strip()]

    lrs = parse_float_list(body.get("learning_rates"), [0.0001, 0.0002])
    ranks = parse_int_list(body.get("lora_ranks"), [16, 32])
    epochs = parse_int_list(body.get("epochs_list"), [3])

    res = sweep_service.generate_grid_sweep(
        model_id=model_id,
        method=method,
        learning_rates=lrs,
        lora_ranks=ranks,
        epochs_list=epochs,
    )
    audit_service.log(
        action="SWEEP_START",
        resource_type="sweep",
        resource_id=res.get("sweep_id"),
        request=request,
        status="SUCCESS",
        details={"model_id": model_id, "method": method, "total_combinations": res.get("total_combinations")},
    )
    return JSONResponse(res)


@router.post("/api/v1/training/stop")
async def stop_training(request: Request, _role=Depends(require_project_role("operator"))):
    curr_job = state.active_job.job_id if state.active_job else None
    if state.active_job and state.active_job.metadata.get("mode") == "celery":
        celery_id = state.active_job.metadata.get("celery_task_id")
        if celery_id and celery_app:
            try:
                celery_app.control.revoke(celery_id, terminate=True, signal="SIGTERM")
            except Exception:
                pass
        state.finish_job(JobStatus.ABORTED)
        await state.add_log("--- [ABORTED] Celery task aborted by user ---")
        audit_service.log(
            action="RUN_CANCEL",
            resource_type="run",
            resource_id=curr_job,
            request=request,
            status="SUCCESS",
            details="Celery task aborted",
        )
        return JSONResponse({"status": "success", "message": "Celery job revoked"})

    aborted = await process_mgr.abort_current_job()
    audit_service.log(
        action="RUN_CANCEL",
        resource_type="run",
        resource_id=curr_job,
        request=request,
        status="SUCCESS" if aborted else "FAILED",
    )
    if aborted:
        return JSONResponse({"status": "success", "message": "Job abort signal sent"})
    return JSONResponse({"status": "error", "message": "No active process to stop"}, status_code=400)


@router.get("/api/v1/hardware", response_class=JSONResponse)
async def get_hardware_profile_api():
    """Return host hardware detection profile."""
    from doctune.pipeline.hardware import get_hardware_profile
    hw = get_hardware_profile()
    return {"status": "success", "hardware": hw.to_dict()}


@router.post("/api/v1/estimate", response_class=JSONResponse)
async def estimate_training_vram_api(request: Request):
    """Calculate VRAM requirement and training feasibility."""
    from doctune.pipeline.estimator import estimate_vram_and_feasibility
    body = {}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = dict(form)

    model_id = body.get("model_id", "meta-llama/Meta-Llama-3-8B-Instruct")
    method = body.get("method", "qlora")
    seq_length = int(body.get("max_seq_length", 1024))
    batch_size = int(body.get("batch_size", 4))
    lora_r = int(body.get("lora_r", 16))

    estimate = estimate_vram_and_feasibility(
        model_id=model_id,
        method=method,
        seq_length=seq_length,
        batch_size=batch_size,
        lora_r=lora_r,
    )
    return JSONResponse({"status": "success", "estimate": estimate})


@router.websocket("/ws/stream")
@router.websocket("/ws/training")
async def websocket_stream_endpoint(websocket: WebSocket):
    # Enforce authentication if auth is enabled
    auth_cfg = config_service.get_auth_config()
    if auth_cfg.get("enabled", False):
        token = websocket.cookies.get("doctune_session") or websocket.query_params.get("token")
        if not token:
            auth_header = websocket.headers.get("authorization")
            if auth_header and auth_header.startswith("Bearer "):
                token = auth_header[7:].strip()
        user_id = auth_service.verify_session_token(token) if token else None
        if not user_id:
            await websocket.close(code=4401, reason="Authentication required")
            return

    await state.connect_ws(websocket)
    try:
        while True:
            # Keep connection open and receive potential client heartbeats/messages
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        state.disconnect_ws(websocket)
    except Exception:
        state.disconnect_ws(websocket)
