"""
web/routers/models.py
---------------------
Model checkpoints manager and adapter merging utility.
"""

import json
import time
import logging
from typing import Optional
from pathlib import Path
from fastapi import APIRouter, Request, Form, Depends, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from sqlalchemy.orm import Session

logger = logging.getLogger("doctune.models")

from doctune.core.paths import ARTIFACTS_ROOT, DATA_ROOT, OUTPUT_GGUF_DIR, PROJECT_ROOT, RUNS_DIR
from doctune.pipeline.common import Config
from doctune.web.state import state, JobType
from doctune.services.process_manager import process_mgr
from doctune.web.templates_config import templates
from doctune.worker.celery_app import is_celery_available, app as celery_app
from doctune.db.session import get_db, SessionLocal, resolve_session
from doctune.db.models import Checkpoint

from doctune.services.hf_model_service import hf_model_service
from doctune.services.audit_service import audit_service
from doctune.web.routers.auth import require_project_role

router = APIRouter()



def get_checkpoint_details(dir_path: Path):
    if not dir_path.exists():
        return None

    files = list(dir_path.glob("*"))
    if not files:
        return None

    total_bytes = sum(f.stat().st_size for f in files if f.is_file())
    adapter_cfg_file = dir_path / "adapter_config.json"
    adapter_cfg = None
    if adapter_cfg_file.exists():
        try:
            with open(adapter_cfg_file, "r", encoding="utf-8") as f:
                adapter_cfg = json.load(f)
        except Exception:
            pass

    return {
        "path": str(dir_path),
        "name": dir_path.name,
        "size_mb": round(total_bytes / (1024 * 1024), 2),
        "files_count": len(files),
        "is_adapter": adapter_cfg_file.exists(),
        "adapter_config": adapter_cfg,
    }


@router.get("/models", response_class=HTMLResponse)
async def models_view(request: Request):
    cfg = Config.load()
    checkpoints = {
        "qlora": get_checkpoint_details(cfg.output_qlora),
        "lora": get_checkpoint_details(cfg.output_lora),
        "fft": get_checkpoint_details(cfg.output_fft),
        "merged": get_checkpoint_details(cfg.output_merged),
    }

    db_checkpoints = []
    try:
        from doctune.db.session import SessionLocal
        from doctune.db.models import Checkpoint
        if SessionLocal:
            db_s = SessionLocal()
            rows = db_s.query(Checkpoint).order_by(Checkpoint.created_at.desc()).all()
            for r in rows:
                db_checkpoints.append({
                    "id": r.id,
                    "name": r.name,
                    "run_id": r.run_id,
                    "adapter_type": r.adapter_type,
                    "step": r.step,
                    "val_loss": r.val_loss,
                    "disk_path": r.disk_path,
                    "s3_bucket": r.s3_bucket,
                    "s3_key": r.s3_key,
                    "size_mb": r.size_mb,
                    "base_model": r.base_model,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                })
            db_s.close()
    except Exception:
        pass

    hub_models = hf_model_service.list_curated_models()
    return templates.TemplateResponse(
        request=request,
        name="models.html",
        context={
            "page_title": "Checkpoints & Model Hub",
            "active_page": "models",
            "checkpoints": checkpoints,
            "db_checkpoints": db_checkpoints,
            "hub_models": hub_models,
            "active_default_model": cfg.model_id,
            "cfg": cfg.to_dict(),
            "active_job": state.active_job.to_dict() if state.active_job else None,
        },
    )


@router.get("/api/v1/models/checkpoints")
async def list_checkpoints(db: Session = Depends(get_db)):
    checkpoints = []
    active_db, should_close = resolve_session(db)
    try:
        if active_db:
            rows = active_db.query(Checkpoint).order_by(Checkpoint.created_at.desc()).all()
            for r in rows:
                checkpoints.append({
                    "id": r.id,
                    "name": r.name,
                    "run_id": r.run_id,
                    "adapter_type": r.adapter_type,
                    "step": r.step,
                    "val_loss": r.val_loss,
                    "disk_path": r.disk_path,
                    "s3_bucket": r.s3_bucket,
                    "s3_key": r.s3_key,
                    "size_mb": r.size_mb,
                    "base_model": r.base_model,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                })
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)
    finally:
        if should_close and active_db:
            active_db.close()
    return JSONResponse({"status": "success", "checkpoints": checkpoints})


@router.get("/api/v1/models/checkpoints/{checkpoint_id}/download-url")
async def get_checkpoint_download_url(checkpoint_id: str, db: Session = Depends(get_db)):
    """Generate presigned S3 download URLs for checkpoint files."""
    from doctune.services.storage_service import storage_service

    active_db, should_close = resolve_session(db)
    if not active_db:
        return JSONResponse({"status": "error", "message": "Database unavailable"}, status_code=503)

    try:
        ckpt = active_db.query(Checkpoint).filter(Checkpoint.id == checkpoint_id).first()
        if not ckpt:
            return JSONResponse({"status": "error", "message": "Checkpoint not found"}, status_code=404)

        if not ckpt.s3_bucket or not ckpt.s3_key:
            return JSONResponse({
                "status": "local_only",
                "disk_path": ckpt.disk_path,
                "message": "Checkpoint is stored only on local disk.",
            })

        objs = storage_service.list_objects(ckpt.s3_bucket, prefix=ckpt.s3_key)
        files = []
        for o in objs:
            url = storage_service.generate_presigned_download_url(
                bucket=ckpt.s3_bucket,
                s3_key=o["key"],
                expires_in=3600,
            )
            files.append({
                "key": o["key"],
                "filename": Path(o["key"]).name,
                "size": o["size"],
                "download_url": url,
            })

        return JSONResponse({
            "status": "success",
            "checkpoint_id": checkpoint_id,
            "bucket": ckpt.s3_bucket,
            "prefix": ckpt.s3_key,
            "files": files,
        })
    finally:
        if should_close and active_db:
            active_db.close()


@router.post("/api/v1/models/checkpoints/{checkpoint_id}/pull")
async def pull_checkpoint_local(checkpoint_id: str, db: Session = Depends(get_db)):
    """Download checkpoint files from MinIO/S3 down to the local worker/web node."""
    from doctune.services.storage_service import storage_service

    active_db, should_close = resolve_session(db)
    if not active_db:
        return JSONResponse({"status": "error", "message": "Database unavailable"}, status_code=503)

    try:
        ckpt = active_db.query(Checkpoint).filter(Checkpoint.id == checkpoint_id).first()
        if not ckpt:
            return JSONResponse({"status": "error", "message": "Checkpoint not found"}, status_code=404)

        if not ckpt.s3_bucket or not ckpt.s3_key:
            return JSONResponse({"status": "error", "message": "Checkpoint has no S3 storage location"}, status_code=400)

        target_dir = Path(ckpt.disk_path) if ckpt.disk_path else PROJECT_ROOT / f"checkpoints/{ckpt.id}"
        success = storage_service.download_dir(ckpt.s3_bucket, ckpt.s3_key, target_dir)
        if success:
            return JSONResponse({
                "status": "success",
                "message": f"Checkpoint pulled successfully to {target_dir}",
                "local_path": str(target_dir),
            })
        return JSONResponse({"status": "error", "message": "Failed to pull files from object storage"}, status_code=500)
    finally:
        if should_close and active_db:
            active_db.close()


@router.post("/api/v1/models/merge")
async def trigger_merge(
    adapter_dir: str = Form(...),
    export_dir: str = Form(...),
    model_id: str = Form("meta-llama/Meta-Llama-3-8B-Instruct"),
    _role=Depends(require_project_role("operator")),
):
    if state.active_job is not None:
        return JSONResponse({"status": "error", "message": "Another job is already running"}, status_code=409)

    src_path = Path(adapter_dir)
    if not (src_path / "adapter_config.json").exists():
        return JSONResponse({"status": "error", "message": f"No adapter_config.json in {adapter_dir}"}, status_code=400)

    run_id = f"merge_{int(time.time())}"
    is_celery = is_celery_available() and celery_app

    # Persist Run entry in PostgreSQL
    try:
        from doctune.db.session import SessionLocal
        from doctune.db.models import Run
        if SessionLocal:
            db_m = SessionLocal()
            run_rec = Run(
                id=run_id,
                model_id=model_id,
                method="MERGE",
                status="RUNNING",
                mode="celery" if is_celery else "local",
            )
            db_m.add(run_rec)
            db_m.commit()
            db_m.close()
    except Exception:
        pass

    # Dual execution: Use Celery if worker cluster & Redis are available, else fallback to local subprocess
    if is_celery:
        job = state.set_job(
            job_type=JobType.MERGING,
            metadata={"adapter_dir": adapter_dir, "export_dir": export_dir, "run_id": run_id, "mode": "celery", "model_id": model_id},
        )
        await state.add_log(f"--- [DISPATCH] Model adapter merge {run_id} dispatched to Celery cluster ---")
        celery_task = celery_app.send_task(
            "doctune.worker.celery_app.task_merge_adapters",
            args=[run_id, adapter_dir, export_dir, model_id],
            queue="training_queue",
        )
        job.metadata["celery_task_id"] = celery_task.id
        return JSONResponse({"status": "started", "job_id": run_id})

    args = [
        "--adapter-dir", adapter_dir,
        "--export-dir", export_dir,
        "--model-id", model_id,
    ]

    await process_mgr.run_pipeline_script(
        job_type=JobType.MERGING,
        script_module="doctune.pipeline.merge_adapters",
        args=args,
        cwd=PROJECT_ROOT,
        metadata={"adapter_dir": adapter_dir, "export_dir": export_dir, "run_id": run_id, "model_id": model_id},
    )

    job_id = state.active_job.job_id if state.active_job else run_id
    return JSONResponse({"status": "started", "job_id": job_id})


@router.post("/api/v1/models/export-gguf")
async def trigger_export_gguf(
    request: Request,
    model_dir: str = Form("output_merged"),
    export_dir: str = Form("output_gguf"),
    model_name: str = Form("doctune-llama3-8b"),
    quantization: str = Form("q4_k_m"),
):
    audit_service.log(
        action="GGUF_EXPORT",
        resource_type="model",
        resource_id=model_name,
        request=request,
        details={"model_dir": model_dir, "export_dir": export_dir, "quantization": quantization},
    )
    if state.active_job is not None:
        return JSONResponse({"status": "error", "message": "Another job is already running"}, status_code=409)

    src_path = Path(model_dir)
    if not src_path.is_absolute():
        src_path = PROJECT_ROOT / model_dir
    if not src_path.exists():
        return JSONResponse({"status": "error", "message": f"Model directory does not exist: {model_dir}"}, status_code=400)

    out_path = Path(export_dir)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / export_dir

    run_id = f"gguf_{int(time.time())}"
    is_celery = is_celery_available() and celery_app

    if is_celery:
        job = state.set_job(
            job_type=JobType.EXPORT_GGUF,
            metadata={"model_dir": str(src_path), "export_dir": str(out_path), "model_name": model_name, "quantization": quantization, "run_id": run_id, "mode": "celery"},
        )
        await state.add_log(f"--- [DISPATCH] GGUF conversion {run_id} dispatched to Celery cluster ---")
        celery_task = celery_app.send_task(
            "doctune.worker.celery_app.task_export_gguf",
            args=[run_id, str(src_path), str(out_path), model_name, quantization],
            queue="training_queue",
        )
        job.metadata["celery_task_id"] = celery_task.id
        return JSONResponse({"status": "started", "job_id": run_id})

    args = [
        "--model-dir", str(src_path),
        "--export-dir", str(out_path),
        "--model-name", model_name,
        "--quantization", quantization,
    ]

    await process_mgr.run_pipeline_script(
        job_type=JobType.EXPORT_GGUF,
        script_module="doctune.pipeline.export_gguf",
        args=args,
        cwd=PROJECT_ROOT,
        metadata={"model_dir": str(src_path), "export_dir": str(out_path), "model_name": model_name, "quantization": quantization, "run_id": run_id},
    )

    job_id = state.active_job.job_id if state.active_job else run_id
    return JSONResponse({"status": "started", "job_id": job_id})


@router.get("/api/v1/models/modelfile")
async def get_ollama_modelfile(model_dir: str = "output_merged", model_name: str = "doctune-llama3-8b"):
    """Generate or retrieve the Ollama Modelfile for a model directory."""
    from doctune.pipeline.export_gguf import detect_chat_template, generate_ollama_modelfile
    src_path = Path(model_dir)
    if not src_path.is_absolute():
        src_path = PROJECT_ROOT / model_dir

    tmpl_cfg = detect_chat_template(src_path)
    gguf_name = f"{model_name}-q4_k_m.gguf"
    content = generate_ollama_modelfile(gguf_name, tmpl_cfg)
    return JSONResponse({
        "status": "success",
        "model_name": model_name,
        "modelfile": content,
        "run_command": f"ollama create {model_name} -f Modelfile",
    })


@router.post("/api/v1/models/ollama/register")
async def register_ollama_model(
    model_name: str = Form("doctune-llama3-8b"),
    modelfile_path: str = Form("output_gguf/Modelfile"),
    ollama_url: str = Form("http://localhost:11434"),
):
    """Trigger local Ollama engine to create the model from generated Modelfile."""
    import httpx
    target = Path(modelfile_path)
    if not target.is_absolute():
        target = PROJECT_ROOT / modelfile_path

    if not target.exists():
        return JSONResponse({"status": "error", "message": f"Modelfile not found at {modelfile_path}"}, status_code=404)

    modelfile_content = target.read_text(encoding="utf-8")
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{ollama_url.rstrip('/')}/api/create",
                json={"name": model_name, "modelfile": modelfile_content, "stream": False},
            )
            if resp.status_code == 200:
                return JSONResponse({
                    "status": "success",
                    "message": f"Successfully registered '{model_name}' in Ollama!",
                    "ollama_response": resp.json() if resp.text else {},
                })
            return JSONResponse({
                "status": "error",
                "message": f"Ollama returned HTTP {resp.status_code}: {resp.text}",
            }, status_code=resp.status_code)
    except Exception as e:
        return JSONResponse({
            "status": "offline",
            "message": f"Could not reach Ollama at {ollama_url}. Use 'bash {target.parent}/run_ollama.sh' locally: {e}",
        })


# ── One-Click GGUF & Ollama Exporter Endpoints ─────────────────────────

@router.post("/api/v1/models/export-one-click")
async def export_one_click_api(
    request: Request,
    run_id: Optional[str] = Form(None),
    checkpoint_id: Optional[str] = Form(None),
    model_dir: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
    quantization: str = Form("q4_k_m"),
    _role=Depends(require_project_role("operator")),
):
    """Automated single-click LoRA merge, GGUF quantization, and Ollama Modelfile packaging."""
    from doctune.services.export_service import export_service
    audit_service.log(
        action="ONE_CLICK_GGUF_EXPORT",
        resource_type="model",
        resource_id=model_name or run_id or checkpoint_id or "unknown",
        request=request,
        details={"run_id": run_id, "checkpoint_id": checkpoint_id, "model_dir": model_dir, "quantization": quantization},
    )
    try:
        res = export_service.export_one_click(
            run_id=run_id,
            checkpoint_id=checkpoint_id,
            model_dir=model_dir,
            model_name=model_name,
            quantization=quantization,
        )
        return JSONResponse(res)
    except Exception as e:
        logger.error("One-click export failed: %s", e)
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


@router.get("/api/v1/models/export-status/{run_id}")
async def get_export_status_api(run_id: str):
    """Retrieve existing export bundle metadata and download links for a run."""
    from doctune.services.export_service import export_service
    info = export_service.get_existing_export(run_id)
    if info:
        return JSONResponse(info)
    return JSONResponse({"status": "not_found", "run_id": run_id}, status_code=404)


@router.get("/api/v1/models/download-file")
async def download_model_file(
    path: str,
    run_id: Optional[str] = None,
    model_name: Optional[str] = None,
):
    """Securely download an exported .gguf, Modelfile, or script."""
    clean_p = Path(path)
    if ".." in clean_p.parts or clean_p.is_absolute():
        raise HTTPException(status_code=400, detail="Invalid file path")

    clean_filename = clean_p.name
    file_path = None

    if run_id:
        candidate = (RUNS_DIR / run_id / "gguf" / clean_p).resolve()
        if candidate.exists() and candidate.is_file():
            file_path = candidate
        else:
            candidate2 = (RUNS_DIR / run_id / "gguf" / clean_filename).resolve()
            if candidate2.exists() and candidate2.is_file():
                file_path = candidate2

    if not file_path and model_name:
        candidate = (OUTPUT_GGUF_DIR / model_name / clean_p).resolve()
        if candidate.exists() and candidate.is_file():
            file_path = candidate
        else:
            candidate2 = (OUTPUT_GGUF_DIR / model_name / clean_filename).resolve()
            if candidate2.exists() and candidate2.is_file():
                file_path = candidate2

    if not file_path:
        candidate_dirs = [
            OUTPUT_GGUF_DIR,
            ARTIFACTS_ROOT,
        ]
        for c in candidate_dirs:
            cand = (c / clean_p).resolve()
            if cand.exists() and cand.is_file():
                file_path = cand
                break
        if not file_path:
            for c in candidate_dirs:
                matches = list(c.glob(f"**/{clean_filename}"))
                if matches:
                    file_path = matches[0].resolve()
                    break

    if not file_path or not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"File {clean_filename} not found.")

    # Prevent downloading outside allowed runtime or project roots
    resolved_file = file_path.resolve()
    allowed_roots = (DATA_ROOT.resolve(), ARTIFACTS_ROOT.resolve(), PROJECT_ROOT.resolve())
    if not any(resolved_file.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(status_code=403, detail="Access denied.")

    media_type = "application/octet-stream"
    if clean_filename.endswith(".gguf"):
        media_type = "application/octet-stream"
    elif clean_filename in ("Modelfile", "run_ollama.sh") or clean_filename.endswith(".txt"):
        media_type = "text/plain"

    return FileResponse(
        path=str(file_path),
        filename=clean_filename,
        media_type=media_type,
    )


# ── Hugging Face Base Models Hub Endpoints ─────────────────────────

@router.get("/api/v1/models/hub")
async def get_hub_models():
    """List curated Hugging Face models decorated with local cache and default status."""
    catalog = hf_model_service.list_curated_models()
    cfg = Config.load()
    return JSONResponse({
        "status": "success",
        "models": catalog,
        "active_default": cfg.model_id,
    })


@router.get("/api/v1/models/hub/search")
async def search_hub_models(q: str = ""):
    """Search text-generation models live on Hugging Face Hub."""
    models = await hf_model_service.search_hf_hub(q)
    cfg = Config.load()
    return JSONResponse({
        "status": "success",
        "models": models,
        "active_default": cfg.model_id,
    })


@router.post("/api/v1/models/hub/set-default")
async def set_default_base_model(model_id: str = Form(...)):
    """Set the system-wide active base model in settings.json and database."""
    success = hf_model_service.set_active_base_model(model_id)
    if success:
        return JSONResponse({"status": "success", "default_model_id": model_id})
    return JSONResponse({"status": "error", "message": "Failed updating default model"}, status_code=500)


@router.post("/api/v1/models/hub/download")
async def trigger_model_download(model_id: str = Form(...)):
    """Trigger background download of base model weights and tokenizer into cache."""
    clean_id = model_id.strip()
    if is_celery_available() and celery_app:
        celery_task = celery_app.send_task(
            "doctune.worker.celery_app.task_download_model",
            args=[clean_id],
            queue="data_prep_queue",
        )
        hf_model_service.register_download_task(clean_id, celery_task_id=celery_task.id)
        return JSONResponse({"status": "started", "task_id": celery_task.id, "model_id": clean_id})
    else:
        import asyncio
        asyncio.create_task(hf_model_service.start_background_download(clean_id))
        return JSONResponse({"status": "started", "model_id": clean_id})


@router.get("/api/v1/models/hub/download-status")
async def get_model_download_status(model_id: str):
    """Poll background download progress and local cache readiness."""
    status_data = hf_model_service.get_download_status(model_id)
    return JSONResponse({
        "status": "success",
        "model_id": model_id,
        "download_status": status_data.get("status", "IDLE"),
        "progress": status_data.get("progress", 0),
        "cached": status_data.get("cached", False),
        "size_gb": status_data.get("size_gb", 0.0),
        "path": status_data.get("path"),
        "error": status_data.get("error"),
        "message": status_data.get("message") or status_data.get("line"),
    })


@router.post("/api/v1/models/push-to-hub", response_class=JSONResponse)
async def push_model_to_hub_api(request: Request):
    """Upload trained LoRA adapters or merged models directly to a Hugging Face Hub repository."""
    body = {}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = dict(form)

    model_name = body.get("model_name", "merged_model").strip()
    repo_id = body.get("repo_id", "").strip()
    private_val = body.get("private", True)
    if isinstance(private_val, str):
        private = private_val.lower() in ("true", "1", "yes")
    else:
        private = bool(private_val)
    token = body.get("token") or None
    commit_msg = body.get("commit_message") or None

    if not repo_id:
        return JSONResponse({"status": "error", "message": "repo_id is required (e.g. 'username/model-name')"}, status_code=400)

    # Resolve local model directory
    cfg = Config()
    candidate_paths = [
        PROJECT_ROOT / "models" / model_name,
        cfg.output_merged,
        cfg.output_qlora,
        cfg.output_lora,
        cfg.output_fft,
    ]
    target_path = None
    for p in candidate_paths:
        if p.exists() and (p / "adapter_config.json").exists() or (p / "config.json").exists():
            target_path = p
            break
        elif p.name == model_name and p.exists():
            target_path = p
            break

    if not target_path or not target_path.exists():
        # Check subdirectories
        sub = PROJECT_ROOT / "models"
        matched = list(sub.glob(f"**/{model_name}"))
        if matched:
            target_path = matched[0]
        else:
            return JSONResponse({"status": "error", "message": f"Model '{model_name}' not found locally to upload"}, status_code=404)

    try:
        res = hf_model_service.push_model_to_hub(
            folder_path=target_path,
            repo_id=repo_id,
            private=private,
            token=token,
            commit_message=commit_msg,
        )
        audit_service.log(
            action="HF_PUSH",
            resource_type="model",
            resource_id=repo_id,
            request=request,
            status="SUCCESS",
            details={"model_name": model_name, "private": private, "commit": commit_msg},
        )
        return JSONResponse(res)
    except Exception as e:
        audit_service.log(
            action="HF_PUSH",
            resource_type="model",
            resource_id=repo_id,
            request=request,
            status="FAILED",
            details={"error": str(e), "model_name": model_name},
        )
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


