"""
web/routers/data_prep.py
------------------------
Document ingestion, file manager, and synthetic Q&A dataset generation studio.
"""

import os
import time
import json
import shutil
import hashlib
import logging
from typing import List, Optional
from pathlib import Path
from fastapi import APIRouter, Request, UploadFile, File, Form, Query, Depends
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, FileResponse
from sqlalchemy.orm import Session

logger = logging.getLogger("doctune.data_prep")

from doctune.core.paths import safe_resolve
from doctune.pipeline.common import PROJECT_ROOT, RAW_DOCS_DIR, DEFAULT_JSONL
from doctune.web.routers.auth import get_project_id
from doctune.web.state import state, JobType
from doctune.services.process_manager import process_mgr
from doctune.services.config_service import config_service
from doctune.services.teacher_service import teacher_service
from doctune.web.templates_config import templates
from doctune.worker.celery_app import is_celery_available, app as celery_app
from doctune.db.session import SessionLocal, get_db, resolve_session
from doctune.db.models import UploadedDocument, DatasetSample
from doctune.services.storage_service import storage_service
from doctune.services.dataset_version_service import dataset_version_service
from doctune.services.audit_service import audit_service
from pydantic import BaseModel


router = APIRouter()



def list_raw_documents():
    RAW_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Try PostgreSQL / SQLite query
    try:
        if SessionLocal:
            db = SessionLocal()
            try:
                docs = db.query(UploadedDocument).order_by(UploadedDocument.uploaded_at.desc()).all()
                if docs:
                    return [
                        {
                            "name": d.filename,
                            "size_kb": round((d.size_bytes or 0) / 1024, 1),
                            "modified": d.uploaded_at.timestamp() if d.uploaded_at else time.time(),
                            "extension": d.file_format or Path(d.filename).suffix.lower(),
                            "status": d.status,
                            "hash": d.file_hash,
                        }
                        for d in docs
                    ]
            finally:
                db.close()
    except Exception:
        pass

    # 2. Disk scan fallback
    files = []
    patterns = ["*.pdf", "*.docx", "*.csv", "*.txt", "*.md", "*.PDF", "*.DOCX", "*.CSV", "*.TXT", "*.MD"]
    found = []
    for pat in patterns:
        found.extend(RAW_DOCS_DIR.glob(pat))

    for p in sorted(set(found)):
        stat = p.stat()
        files.append({
            "name": p.name,
            "size_kb": round(stat.st_size / 1024, 1),
            "modified": stat.st_mtime,
            "extension": p.suffix.lower(),
            "status": "READY",
        })
    return files


def load_dataset_samples(offset: int = 0, limit: int = 25, status: Optional[str] = None):
    # 1. Try DB query
    try:
        if SessionLocal:
            db = SessionLocal()
            try:
                query = db.query(DatasetSample)
                if status:
                    query = query.filter(DatasetSample.status == status)
                total = query.count()
                if total > 0:
                    samples_orm = query.order_by(DatasetSample.created_at.asc()).offset(offset).limit(limit).all()
                    samples = [
                        {
                            "id": s.id,
                            "status": s.status,
                            "quality_score": s.quality_score,
                            "messages": [
                                {"role": "system", "content": s.system_prompt or ""},
                                {"role": "user", "content": s.user_instruction},
                                {"role": "assistant", "content": s.assistant_response},
                            ],
                        }
                        for s in samples_orm
                    ]
                    return {"total": total, "samples": samples, "offset": offset, "limit": limit}
            finally:
                db.close()
    except Exception:
        pass

    # 2. Disk fallback & seed DB
    if not DEFAULT_JSONL.exists():
        storage_service.download_file(storage_service.bucket_datasets, "private_docs.jsonl", DEFAULT_JSONL)

    if not DEFAULT_JSONL.exists():
        return {"total": 0, "samples": []}

    samples = []
    total = 0
    all_raw = []
    with open(DEFAULT_JSONL, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            total += 1
            try:
                data = json.loads(line.strip())
                all_raw.append(data)
                if offset <= idx < offset + limit:
                    samples.append(data)
            except Exception:
                pass

    # Seed DB if empty
    if total > 0 and SessionLocal:
        try:
            db = SessionLocal()
            try:
                if db.query(DatasetSample).count() == 0:
                    for i, item in enumerate(all_raw):
                        msgs = item.get("messages", [])
                        sys_p = next((m.get("content", "") for m in msgs if m.get("role") == "system"), None)
                        usr_p = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                        ast_p = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
                        if usr_p:
                            sample_obj = DatasetSample(
                                id=f"sample_{i+1:05d}",
                                system_prompt=sys_p,
                                user_instruction=usr_p,
                                assistant_response=ast_p,
                                status="APPROVED",
                            )
                            db.add(sample_obj)
                    db.commit()
            finally:
                db.close()
        except Exception:
            pass

    return {"total": total, "samples": samples, "offset": offset, "limit": limit}


@router.get("/data-prep", response_class=HTMLResponse)
async def data_prep_view(request: Request, page: int = Query(1, ge=1)):
    limit = 15
    offset = (page - 1) * limit

    files = list_raw_documents()
    dataset_info = load_dataset_samples(offset=offset, limit=limit)
    total_pages = max(1, (dataset_info["total"] + limit - 1) // limit)
    settings = config_service.get_settings()
    presets = teacher_service.get_presets()

    return templates.TemplateResponse(
        request=request,
        name="data_prep.html",
        context={
            "page_title": "Document Ingestion & Dataset Studio",
            "active_page": "data_prep",
            "files": files,
            "samples": dataset_info["samples"],
            "total_samples": dataset_info["total"],
            "current_page": page,
            "total_pages": total_pages,
            "settings": settings,
            "presets": presets,
            "dataset_versions": dataset_version_service.list_versions(),
            "active_dataset_version": dataset_version_service.get_active_version(),
            "active_job": state.active_job.to_dict() if state.active_job else None,
            "active_logs": list(state.log_buffer),
        },
    )


@router.get("/api/v1/dataset/preview", response_class=JSONResponse)
async def dataset_preview_api(offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100)):
    """API endpoint to fetch paginated JSONL dataset samples."""
    return load_dataset_samples(offset=offset, limit=limit)


@router.get("/api/v1/dataset/samples", response_class=JSONResponse)
async def get_dataset_samples_api(
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=100),
    status: Optional[str] = Query(None),
):
    """API endpoint to query dataset samples with status filter and pagination."""
    data = load_dataset_samples(offset=offset, limit=limit, status=status)
    return JSONResponse({"status": "success", **data})



@router.get("/api/v1/teacher/presets", response_class=JSONResponse)
async def get_teacher_presets_api():
    """Return all provider presets with host/docker URL mappings."""
    return {"presets": teacher_service.get_presets()}


@router.get("/api/v1/teacher/models", response_class=JSONResponse)
async def get_teacher_models_api(
    provider: str = Query("ollama"),
    base_url: str = Query(""),
    api_key: str = Query(""),
):
    """Dynamically discover pulled/available models from the target runner or API."""
    if not base_url:
        preset = teacher_service.get_presets().get(provider, {})
        base_url = preset.get("effective_base_url", "http://localhost:11434/v1")
    models = await teacher_service.fetch_available_models(provider=provider, base_url=base_url, api_key=api_key)
    return {"status": "success", "models": models}


@router.post("/api/v1/teacher/test", response_class=JSONResponse)
async def test_teacher_connection_api(request: Request):
    """Live verification and latency benchmarking of the teacher LLM endpoint."""
    body = {}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = dict(form)

    provider = body.get("provider", "ollama")
    base_url = body.get("base_url") or body.get("teacher_url", "")
    api_key = body.get("api_key") or body.get("teacher_api_key", "")
    model = body.get("model") or body.get("teacher_model", "")

    if not base_url:
        preset = teacher_service.get_presets().get(provider, {})
        base_url = preset.get("effective_base_url", "http://localhost:11434/v1")

    result = await teacher_service.test_connection(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
    )
    return JSONResponse(result)


@router.post("/api/v1/teacher/pull", response_class=JSONResponse)
async def pull_teacher_model_api(request: Request):
    """Trigger background download/pull of a teacher model into Ollama or llama.cpp."""
    body = {}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = dict(form)

    provider = body.get("provider", "ollama")
    base_url = body.get("base_url") or body.get("teacher_url", "")
    api_key = body.get("api_key") or body.get("teacher_api_key", "")
    model = body.get("model") or body.get("teacher_model", "")

    if not model or not model.strip():
        return JSONResponse({"status": "error", "message": "Model name is required to pull."}, status_code=400)

    if not base_url:
        preset = teacher_service.get_presets().get(provider, {})
        base_url = preset.get("effective_base_url", "http://localhost:11434/v1")

    res = teacher_service.start_pull_task(
        provider=provider,
        base_url=base_url,
        model=model.strip(),
        api_key=api_key.strip() if api_key else "",
    )
    return JSONResponse(res)


@router.get("/api/v1/teacher/pull-status", response_class=JSONResponse)
async def get_teacher_pull_status_api(
    provider: str = Query("ollama"),
    model: str = Query(...),
):
    """Poll live download/pull status of a model."""
    status_info = teacher_service.get_pull_status(provider=provider, model=model)
    return JSONResponse(status_info)


@router.post("/api/v1/documents/upload")
async def upload_documents(request: Request, files: List[UploadFile] = File(...)):
    try:
        RAW_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.error("Failed to access RAW_DOCS_DIR %s: %s", RAW_DOCS_DIR, e)
        audit_service.log(
            action="DOC_UPLOAD",
            resource_type="document",
            request=request,
            status="FAILED",
            details={"error": f"Storage directory inaccessible: {e}"},
        )
        return JSONResponse({"status": "error", "message": f"Storage directory inaccessible: {e}"}, status_code=500)

    uploaded = []
    errors = []
    allowed_exts = {".pdf", ".docx", ".csv", ".txt", ".md"}

    db = SessionLocal() if SessionLocal else None
    try:
        for f in files:
            if not f or not f.filename:
                continue

            # Strip any directory path prefixes or traversal
            clean_filename = Path(f.filename).name.strip()
            if not clean_filename:
                continue

            ext = Path(clean_filename).suffix.lower()
            if ext not in allowed_exts:
                err_msg = f"Skipped '{clean_filename}': unsupported extension '{ext}'"
                errors.append(err_msg)
                audit_service.log(
                    action="DOC_UPLOAD",
                    resource_type="document",
                    resource_id=clean_filename,
                    request=request,
                    status="FAILED",
                    details={"error": err_msg},
                )
                continue

            project_id = get_project_id(request)
            if project_id and project_id != "proj_default":
                dest = safe_resolve(RAW_DOCS_DIR, project_id, clean_filename)
                dest.parent.mkdir(parents=True, exist_ok=True)
            else:
                dest = safe_resolve(RAW_DOCS_DIR, clean_filename)
            hasher = hashlib.sha256()

            try:
                await f.seek(0)
                with open(dest, "wb") as out:
                    while chunk := await f.read(65536):
                        hasher.update(chunk)
                        out.write(chunk)
            except Exception as fe:
                logger.error("Failed writing uploaded file %s to disk: %s", clean_filename, fe)
                errors.append(f"Failed writing '{clean_filename}': {fe}")
                audit_service.log(
                    action="DOC_UPLOAD",
                    resource_type="document",
                    resource_id=clean_filename,
                    request=request,
                    status="FAILED",
                    details={"error": str(fe)},
                )
                continue

            file_hash = hasher.hexdigest()
            file_size = dest.stat().st_size
            uploaded.append(clean_filename)

            # Object storage upload (MinIO S3 or transparent .storage fallback), scoped by project_id
            s3_bucket = storage_service.bucket_docs
            s3_key = (
                clean_filename
                if not project_id or project_id == "proj_default"
                else f"{project_id}/{clean_filename}"
            )
            try:
                storage_service.upload_file(dest, s3_bucket, s3_key)
            except Exception as se:
                logger.warning("MinIO S3 upload notice for %s: %s", clean_filename, se)

            # PostgreSQL metadata record (project-scoped to prevent cross-tenant collisions)
            if db:
                try:
                    doc_id = (
                        f"doc_{file_hash[:16]}"
                        if not project_id or project_id == "proj_default"
                        else f"doc_{project_id}_{file_hash[:16]}"
                    )
                    existing = (
                        db.query(UploadedDocument)
                        .filter(UploadedDocument.id == doc_id, UploadedDocument.project_id == project_id)
                        .first()
                    )
                    if existing:
                        existing.filename = clean_filename
                        existing.disk_path = str(dest)
                        existing.size_bytes = file_size
                        existing.status = "READY"
                        existing.s3_bucket = s3_bucket
                        existing.s3_key = s3_key
                    else:
                        doc_rec = UploadedDocument(
                            id=doc_id,
                            project_id=project_id,
                            filename=clean_filename,
                            disk_path=str(dest),
                            file_hash=file_hash,
                            file_format=ext,
                            status="READY",
                            size_bytes=file_size,
                            s3_bucket=s3_bucket,
                            s3_key=s3_key,
                        )
                        db.add(doc_rec)
                    db.commit()
                except Exception as dbe:
                    logger.warning("Failed saving document metadata to DB for %s: %s", clean_filename, dbe)
                    try:
                        db.rollback()
                    except Exception:
                        pass

            # Audit record for successful upload
            audit_service.log(
                action="DOC_UPLOAD",
                resource_type="document",
                resource_id=clean_filename,
                request=request,
                status="SUCCESS",
                details={"size_bytes": file_size, "sha256": file_hash, "format": ext},
            )
    except Exception as e:
        logger.error("Unhandled error during document upload: %s", e, exc_info=True)
        return JSONResponse({"status": "error", "message": f"Upload failed: {str(e)}"}, status_code=500)
    finally:
        if db:
            db.close()

    if not uploaded and errors:
        return JSONResponse({"status": "error", "message": "; ".join(errors)}, status_code=400)

    return JSONResponse({
        "status": "success",
        "uploaded": uploaded,
        "warnings": errors if errors else None,
    })


@router.post("/api/v1/documents/delete")
async def delete_document(request: Request, filename: Optional[str] = Form(None)):
    clean_name = filename
    if not clean_name:
        try:
            body = await request.json()
            clean_name = body.get("filename")
        except Exception:
            pass
    if not clean_name:
        clean_name = request.query_params.get("filename")

    if not clean_name or not clean_name.strip():
        return JSONResponse({"status": "error", "message": "Missing 'filename' parameter"}, status_code=400)

    base_name = os.path.basename(clean_name.strip())
    target = (RAW_DOCS_DIR / base_name).resolve()

    # 1. Unlink from local disk if present
    if str(target).startswith(str(RAW_DOCS_DIR.resolve())) and target.exists():
        try:
            target.unlink()
        except Exception:
            pass

    # 2. Delete from MinIO S3 bucket
    try:
        storage_service.delete_file(storage_service.bucket_docs, base_name)
    except Exception:
        pass

    # 3. Delete from PostgreSQL / SQLite metadata table
    if SessionLocal:
        try:
            db = SessionLocal()
            db.query(UploadedDocument).filter(UploadedDocument.filename == base_name).delete()
            db.commit()
            db.close()
        except Exception:
            pass

    # 4. Remove vectorized chunks from ChromaDB store
    try:
        from doctune.pipeline.rag.chroma_store import chroma_store
        chroma_store.delete_document(base_name)
    except Exception:
        pass

    audit_service.log(
        action="DOC_DELETE",
        resource_type="document",
        resource_id=base_name,
        request=request,
        status="SUCCESS",
    )
    return JSONResponse({
        "status": "deleted",
        "deleted": True,
        "filename": base_name,
        "message": f"Successfully deleted {base_name}",
    })


@router.delete("/api/v1/dataset/samples/clear", response_class=JSONResponse)
async def clear_dataset_samples(request: Request):
    """Purge all instruction samples from the database and truncate the active JSONL file."""
    # 1. Truncate local active file
    if DEFAULT_JSONL.exists():
        try:
            with open(DEFAULT_JSONL, "w", encoding="utf-8") as f:
                pass
        except Exception:
            pass

    # 2. Clear Database records
    deleted_count = 0
    if SessionLocal:
        try:
            db = SessionLocal()
            deleted_count = db.query(DatasetSample).delete()
            db.commit()
            db.close()
        except Exception:
            pass

    audit_service.log(
        action="DATASET_CLEAR",
        resource_type="dataset",
        resource_id="private_docs",
        request=request,
        status="SUCCESS",
        details={"deleted_samples": deleted_count},
    )
    return JSONResponse({"status": "success", "message": "Active dataset instruction pairs cleared successfully", "deleted": deleted_count})


@router.get("/api/v1/documents/{filename}/download-url")
async def get_document_download_url(filename: str):
    """Generate a presigned download URL for a raw document or serve file."""
    if storage_service.is_s3_enabled():
        url = storage_service.generate_presigned_download_url(
            bucket=storage_service.bucket_docs,
            s3_key=filename,
            expires_in=3600,
        )
        if url:
            return JSONResponse({"status": "success", "url": url, "filename": filename})
    dest = RAW_DOCS_DIR / filename
    if dest.exists():
        return JSONResponse({"status": "local", "path": str(dest), "filename": filename})
    return JSONResponse({"status": "error", "message": "Document not found"}, status_code=404)


class SampleEditPayload(BaseModel):
    user_instruction: Optional[str] = None
    assistant_response: Optional[str] = None
    status: Optional[str] = None


@router.put("/api/v1/dataset/samples/{sample_id}")
async def edit_dataset_sample(sample_id: str, payload: SampleEditPayload, db: Session = Depends(get_db)):
    """Edit instruction, assistant response, or status in PostgreSQL."""
    active_db, should_close = resolve_session(db)
    if not active_db:
        return JSONResponse({"status": "error", "message": "Database unavailable"}, status_code=503)

    try:
        sample = active_db.query(DatasetSample).filter(DatasetSample.id == sample_id).first()
        if not sample:
            return JSONResponse({"status": "error", "message": "Sample not found"}, status_code=404)
        if payload.user_instruction is not None:
            sample.user_instruction = payload.user_instruction
            sample.status = "EDITED"
        if payload.assistant_response is not None:
            sample.assistant_response = payload.assistant_response
            sample.status = "EDITED"
        if payload.status is not None:
            sample.status = payload.status
        active_db.commit()
        return JSONResponse({
            "status": "success",
            "sample_id": sample_id,
            "sample": {
                "id": sample.id,
                "user_instruction": sample.user_instruction,
                "assistant_response": sample.assistant_response,
                "status": sample.status,
            },
        })
    finally:
        if should_close and active_db:
            active_db.close()


@router.post("/api/v1/dataset/samples/{sample_id}/status")
async def update_sample_status(request: Request, sample_id: str, db: Session = Depends(get_db)):
    """Approve or reject a synthetic instruction sample."""
    active_db, should_close = resolve_session(db)
    if not active_db:
        return JSONResponse({"status": "error", "message": "Database unavailable"}, status_code=503)

    status_val = ""
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        status_val = body.get("status", "")
    else:
        form = await request.form()
        status_val = form.get("status", "")

    if not status_val:
        return JSONResponse({"status": "error", "message": "Missing status parameter"}, status_code=400)

    try:
        sample = active_db.query(DatasetSample).filter(DatasetSample.id == sample_id).first()
        if not sample:
            return JSONResponse({"status": "error", "message": "Sample not found"}, status_code=404)
        sample.status = status_val.upper()
        active_db.commit()
        return JSONResponse({"status": "success", "sample_id": sample_id, "sample_status": sample.status})
    finally:
        if should_close and active_db:
            active_db.close()



@router.post("/api/v1/dataset/export-jsonl")
async def export_curated_dataset(
    request: Request,
    db: Session = Depends(get_db),
):
    """Export all approved and edited samples from PostgreSQL to private_docs.jsonl and create an immutable tagged version."""
    active_db, should_close = resolve_session(db)
    if not active_db:
        return JSONResponse({"status": "error", "message": "Database unavailable"}, status_code=503)

    tag = None
    description = None
    try:
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            body = await request.json()
            tag = body.get("tag")
            description = body.get("description")
        else:
            form = await request.form()
            tag = form.get("tag")
            description = form.get("description")
    except Exception:
        pass

    try:
        samples = active_db.query(DatasetSample).filter(DatasetSample.status != "REJECTED").order_by(DatasetSample.created_at.asc()).all()
        if not samples:
            return JSONResponse({"status": "error", "message": "No approved samples to export"}, status_code=400)

        DEFAULT_JSONL.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with open(DEFAULT_JSONL, "w", encoding="utf-8") as f:
            for s in samples:
                msgs = []
                if s.system_prompt:
                    msgs.append({"role": "system", "content": s.system_prompt})
                msgs.append({"role": "user", "content": s.user_instruction})
                msgs.append({"role": "assistant", "content": s.assistant_response})
                f.write(json.dumps({"messages": msgs}) + "\n")
                count += 1

        # Create immutable version snapshot with SHA-256 fingerprint
        version_entry = dataset_version_service.create_version_from_file(
            DEFAULT_JSONL,
            tag=tag,
            description=description,
            set_active=True,
        )

        # Upload to MinIO/S3 datasets bucket
        storage_service.upload_file(DEFAULT_JSONL, storage_service.bucket_datasets, "private_docs.jsonl")

        audit_service.log(
            action="DATASET_EXPORT",
            resource_type="dataset",
            resource_id=version_entry.get("version_tag") if version_entry else "private_docs.jsonl",
            request=request,
            status="SUCCESS",
            details={
                "exported_count": count,
                "version_tag": version_entry.get("version_tag") if version_entry else None,
                "file_hash": version_entry.get("file_hash") if version_entry else None,
            },
        )

        return JSONResponse({
            "status": "success",
            "exported_count": count,
            "path": str(DEFAULT_JSONL),
            "version": version_entry,
            "s3_bucket": storage_service.bucket_datasets,
            "s3_key": "private_docs.jsonl",
        })
    finally:
        if should_close and active_db:
            active_db.close()


@router.get("/api/v1/dataset/versions", response_class=JSONResponse)
async def list_dataset_versions_api():
    """List all immutable dataset snapshots, checksums, and active status."""
    return {
        "status": "success",
        "versions": dataset_version_service.list_versions(),
        "active_version": dataset_version_service.get_active_version(),
    }


@router.post("/api/v1/dataset/versions/activate", response_class=JSONResponse)
async def activate_dataset_version_api(request: Request):
    """Set a specific dataset version snapshot as active for training runs."""
    body = {}
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = dict(form)

    version_id = body.get("version_id", "")
    if not version_id:
        return JSONResponse({"status": "error", "message": "version_id is required"}, status_code=400)

    success = dataset_version_service.activate_version(version_id)
    if not success:
        audit_service.log(
            action="VERSION_ACTIVATE",
            resource_type="dataset_version",
            resource_id=version_id,
            request=request,
            status="FAILED",
            details={"error": f"Version '{version_id}' not found"},
        )
        return JSONResponse({"status": "error", "message": f"Version '{version_id}' not found"}, status_code=404)

    active = dataset_version_service.get_active_version()
    audit_service.log(
        action="VERSION_ACTIVATE",
        resource_type="dataset_version",
        resource_id=version_id,
        request=request,
        status="SUCCESS",
        details={"version_id": version_id, "active_tag": active.get("version_tag") if active else None},
    )
    return {"status": "success", "message": f"Activated dataset version '{version_id}'", "active_version": active}


@router.get("/api/v1/dataset/download-url")
async def get_dataset_download_url():
    """Generate a presigned download URL for the instruction dataset."""
    if storage_service.is_s3_enabled():
        url = storage_service.generate_presigned_download_url(
            bucket=storage_service.bucket_datasets,
            s3_key="private_docs.jsonl",
            expires_in=3600,
        )
        if url:
            return JSONResponse({"status": "success", "url": url, "filename": "private_docs.jsonl"})
    if DEFAULT_JSONL.exists():
        return JSONResponse({"status": "local", "path": str(DEFAULT_JSONL), "filename": "private_docs.jsonl"})
    return JSONResponse({"status": "error", "message": "Dataset not found"}, status_code=404)


@router.get("/api/v1/dataset/snapshots/{version_id}/info", response_class=JSONResponse)
async def get_snapshot_info(version_id: str):
    """Retrieve full metadata for a specific dataset version snapshot."""
    entry = dataset_version_service.get_version(version_id)
    if not entry:
        return JSONResponse({"status": "error", "message": f"Snapshot '{version_id}' not found"}, status_code=404)
    return JSONResponse({"status": "success", "data": entry})


@router.get("/api/v1/dataset/snapshots/{version_id}/download")
async def download_snapshot_file(version_id: str):
    """Download a dataset snapshot JSONL file directly through the server, streaming from disk or MinIO."""
    entry = dataset_version_service.get_version(version_id)
    if not entry:
        return JSONResponse({"status": "error", "message": f"Snapshot '{version_id}' not found"}, status_code=404)

    local_path = Path(entry.get("path", ""))
    filename = entry.get("filename") or f"{version_id}.jsonl"

    if local_path.exists():
        return FileResponse(path=str(local_path), filename=filename, media_type="application/x-jsonlines")

    # If missing from local disk, pull from MinIO S3 into local cache and stream
    if storage_service.is_s3_enabled():
        s3_key = entry.get("s3_key") or f"datasets/{filename}"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if storage_service.download_file(storage_service.bucket_datasets, s3_key, local_path):
            return FileResponse(path=str(local_path), filename=filename, media_type="application/x-jsonlines")

    return JSONResponse({"status": "error", "message": "File not found locally or in S3"}, status_code=404)


@router.delete("/api/v1/dataset/snapshots/{version_id}", response_class=JSONResponse)
async def delete_dataset_snapshot_api(version_id: str, request: Request):
    """Delete a dataset snapshot from MinIO S3, local disk, and the version catalog."""
    success = dataset_version_service.delete_version(version_id)
    if not success:
        return JSONResponse({"status": "error", "message": f"Snapshot '{version_id}' not found"}, status_code=404)

    audit_service.log(
        action="SNAPSHOT_DELETE",
        resource_type="dataset_version",
        resource_id=version_id,
        request=request,
        status="SUCCESS",
        details={"version_id": version_id},
    )
    return JSONResponse({"status": "success", "message": f"Snapshot '{version_id}' successfully deleted"})


@router.get("/api/v1/data-prep/pii-audit", response_class=JSONResponse)
async def get_latest_pii_audit():
    """Retrieve the aggregated PII scrubbed report from the latest ingestion pass."""
    from doctune.pipeline.common import DATA_DIR
    audit_path = DATA_DIR / "pii_audit_latest.json"
    if audit_path.exists():
        try:
            with open(audit_path, "r", encoding="utf-8") as f:
                return JSONResponse({"status": "success", "data": json.load(f)})
        except Exception as e:
            return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

    # Check MinIO
    if storage_service.is_s3_enabled():
        tmp_target = DATA_DIR / "pii_audit_latest.json"
        if storage_service.download_file(storage_service.bucket_datasets, "pii_audits/latest.json", tmp_target):
            try:
                with open(tmp_target, "r", encoding="utf-8") as f:
                    return JSONResponse({"status": "success", "data": json.load(f)})
            except Exception:
                pass

    return JSONResponse({
        "status": "empty",
        "message": "No PII audit data recorded yet. Run ingestion with PII scrubbing enabled to generate an audit report.",
        "data": {
            "total_entities_scrubbed": 0,
            "entity_counts": {},
            "files_scrubbed": [],
        }
    })


@router.post("/api/v1/data-prep/start")
async def start_data_prep(
    teacher_provider: str = Form(""),
    teacher_url: str = Form(""),
    teacher_model: str = Form(""),
    teacher_api_key: str = Form(""),
    max_chunks: int = Form(3),
    chunk_size: int = Form(1000),
    overlap: int = Form(150),
    workers: int = Form(12),
    redact_pii: bool = Form(True),
    pii_mode: str = Form("placeholder"),
    dataset_name: str = Form("private_docs"),
):
    if state.active_job is not None:
        return JSONResponse({"status": "error", "message": "Another job is already running"}, status_code=409)

    # Fallback to configured settings if parameters are omitted or blank
    settings = config_service.get_settings()
    qa_cfg = settings.get("data_prep", {}).get("qa_generator", {})
    provider = teacher_provider or qa_cfg.get("provider", "ollama")
    preset = teacher_service.get_presets().get(provider, {})

    raw_url = teacher_url or qa_cfg.get("base_url") or preset.get("effective_base_url", "http://localhost:11434/v1")
    final_url = teacher_service.normalize_base_url(provider, raw_url)
    final_model = teacher_model or qa_cfg.get("model") or preset.get("default_model", "llama3.1:latest")
    final_api_key = (teacher_api_key.strip() if teacher_api_key else "") or (qa_cfg.get("api_key", "").strip() if qa_cfg.get("api_key") else "") or "not-needed"

    clean_ds_name = "".join(c for c in (dataset_name or "private_docs").strip() if c.isalnum() or c in ("-", "_")).strip("-_") or "private_docs"

    args = [
        "--teacher-url", final_url,
        "--teacher-model", final_model,
        "--teacher-api-key", final_api_key,
        "--max-chunks", str(max_chunks),
        "--chunk-size", str(chunk_size),
        "--overlap", str(overlap),
        "--workers", str(workers),
        "--dataset-name", clean_ds_name,
    ]
    if redact_pii:
        args.extend(["--redact-pii", "--pii-mode", pii_mode])
    else:
        args.append("--no-redact-pii")

    if is_celery_available() and celery_app:
        run_id = f"prep_{int(time.time())}"
        job = state.set_job(
            job_type=JobType.DATA_PREP,
            metadata={"teacher_model": final_model, "teacher_url": final_url, "provider": provider, "run_id": run_id, "mode": "celery", "redact_pii": redact_pii, "dataset_name": clean_ds_name},
        )
        from datetime import datetime
        now_str = datetime.now().strftime("%H:%M:%S")
        await state.add_log(f"[{now_str}] [DISPATCH] Data preparation job {run_id} dispatched to Celery cluster (Dataset: {clean_ds_name}, PII: {redact_pii})")
        celery_task = celery_app.send_task(
            "doctune.worker.celery_app.task_prepare_data",
            args=[run_id, final_url, final_model, final_api_key, max_chunks, chunk_size, overlap, workers, redact_pii, pii_mode, clean_ds_name],
            queue="data_prep_queue",
        )
        job.metadata["celery_task_id"] = celery_task.id
        return JSONResponse({"status": "started", "job_id": run_id})

    await process_mgr.run_pipeline_script(
        job_type=JobType.DATA_PREP,
        script_module="doctune.pipeline.prepare_data",
        args=args,
        cwd=PROJECT_ROOT,
        metadata={"teacher_model": final_model, "teacher_url": final_url, "provider": provider, "redact_pii": redact_pii, "dataset_name": clean_ds_name},
    )

    job_id = state.active_job.job_id if state.active_job else "job_data_prep"
    return JSONResponse({"status": "started", "job_id": job_id})


class PIIScrubPreviewPayload(BaseModel):
    text: str
    mode: Optional[str] = "placeholder"


@router.post("/api/v1/data-prep/preview-redaction")
async def preview_pii_redaction(payload: PIIScrubPreviewPayload):
    """Preview PII redaction and detected entities on a text snippet."""
    from doctune.pipeline.pii_redactor import PIIRedactor
    redactor = PIIRedactor(mode=payload.mode or "placeholder")
    matches = redactor.analyze(payload.text)
    redacted_text, counts = redactor.redact(payload.text)

    return JSONResponse({
        "status": "success",
        "original_text": payload.text,
        "redacted_text": redacted_text,
        "counts": counts,
        "entities_detected": [
            {
                "entity": m["entity"],
                "text": m["text"],
                "start": m["start"],
                "end": m["end"],
            }
            for m in matches
        ],
    })



