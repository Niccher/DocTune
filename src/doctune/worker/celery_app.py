"""
web/celery_app.py
-----------------
Distributed Celery application definition and task registry for LLM training,
dataset chunking, adapter merging, and Redis Pub/Sub metric streaming.
"""

import os
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("doctune.celery")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

HAS_CELERY = False
try:
    from celery import Celery
    HAS_CELERY = True
except ImportError:
    pass

if HAS_CELERY:
    app = Celery(
        "doctune_studio",
        broker=REDIS_URL,
        backend=REDIS_URL,
    )

    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,
        task_track_started=True,
        task_time_limit=86400,          # 24 hours max for large fine-tuning jobs
        worker_prefetch_multiplier=1,   # 1 job per worker to prevent GPU collisions
        task_routes={
            "doctune.worker.celery_app.task_train_model": {"queue": "training_queue"},
            "doctune.worker.celery_app.task_merge_adapters": {"queue": "training_queue"},
            "doctune.worker.celery_app.task_export_gguf": {"queue": "training_queue"},
            "doctune.worker.celery_app.task_train_dpo": {"queue": "training_queue"},
            "doctune.worker.celery_app.task_prepare_data": {"queue": "data_prep_queue"},
            "doctune.worker.celery_app.task_build_rag_index": {"queue": "data_prep_queue"},
            "doctune.worker.celery_app.task_download_model": {"queue": "data_prep_queue"},
            "doctune.worker.celery_app.task_reconcile_orphan_jobs": {"queue": "maintenance_queue"},
            "doctune.worker.celery_app.task_cleanup_storage": {"queue": "maintenance_queue"},
        },
        beat_schedule={
            "reconcile-orphan-jobs-every-60s": {
                "task": "doctune.worker.celery_app.task_reconcile_orphan_jobs",
                "schedule": 60.0,
            },
            "cleanup-storage-hourly": {
                "task": "doctune.worker.celery_app.task_cleanup_storage",
                "schedule": 3600.0,
            },
        },
    )
else:
    app = None


_redis_pool = None
_redis_client = None


def get_redis_client():
    """Return a module-level singleton Redis client backed by a shared ConnectionPool."""
    global _redis_pool, _redis_client
    if _redis_client is not None:
        return _redis_client
    try:
        import redis
        _redis_pool = redis.ConnectionPool.from_url(
            REDIS_URL,
            max_connections=32,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
            decode_responses=True,
        )
        _redis_client = redis.Redis(connection_pool=_redis_pool)
        return _redis_client
    except Exception as e:
        logger.debug("Failed creating shared Redis client: %s", e)
        return None


def is_celery_available() -> bool:
    """Check if Celery app is initialized and Redis broker is reachable."""
    if not HAS_CELERY or not app:
        return False
    try:
        r = get_redis_client()
        return bool(r and r.ping())
    except Exception:
        return False


def publish_redis_event(channel: str, event_data: Dict[str, Any]):
    """Publish a real-time event to a Redis Pub/Sub channel using the shared pool."""
    try:
        r = get_redis_client()
        if r is not None:
            r.publish(channel, json.dumps(event_data))
    except Exception as e:
        logger.debug("Redis publish skipped or unavailable: %s", e)


if HAS_CELERY and app:
    @app.task(
        name="doctune.worker.celery_app.task_reconcile_orphan_jobs",
        acks_late=True,
        reject_on_worker_lost=True,
    )
    def task_reconcile_orphan_jobs():
        """Periodic reaper task marking jobs without heartbeats as FAILED (lost)."""
        from doctune.services.queue_manager import queue_manager
        count = queue_manager.reconcile_orphan_jobs(timeout_sec=300)
        return {"reconciled": count}

    @app.task(
        name="doctune.worker.celery_app.task_cleanup_storage",
        acks_late=True,
        reject_on_worker_lost=True,
    )
    def task_cleanup_storage(retention_days: int = 30):
        """Periodic maintenance task pruning old run artifacts, expired sessions, and unreferenced dataset snapshots."""
        import shutil
        from datetime import timedelta
        from doctune.core.paths import RUNS_DIR, DATASETS_DIR
        from doctune.db.session import SessionLocal, HAS_SQLALCHEMY
        from doctune.db.models import Run, UserSession, DatasetVersion, now_utc

        retention = int(os.getenv("DOCTUNE_RETENTION_DAYS", str(retention_days)))
        cutoff = now_utc() - timedelta(days=max(1, retention))

        pruned_runs = 0
        pruned_sessions = 0
        pruned_snapshots = 0

        if HAS_SQLALCHEMY and SessionLocal:
            try:
                with SessionLocal() as db:
                    # 1. Prune expired user sessions
                    expired_q = db.query(UserSession).filter(UserSession.expires_at < now_utc())
                    pruned_sessions = expired_q.delete(synchronize_session=False)
                    db.commit()

                    # 2. Prune old terminal run artifact directories
                    old_runs = db.query(Run).filter(
                        Run.status.in_(["COMPLETED", "FAILED", "ABORTED", "CANCELLED"]),
                        Run.completed_at.isnot(None),
                        Run.completed_at < cutoff,
                    ).all()
                    for r in old_runs:
                        run_dir = RUNS_DIR / r.id
                        if run_dir.exists() and run_dir.is_dir():
                            try:
                                shutil.rmtree(run_dir)
                                pruned_runs += 1
                            except Exception as rm_err:
                                logger.warning("Failed pruning old run dir %s: %s", run_dir, rm_err)

                    # 3. Prune unreferenced dataset snapshots on disk
                    versions_dir = DATASETS_DIR / "versions"
                    if versions_dir.exists() and versions_dir.is_dir():
                        referenced_names = set()
                        for dv in db.query(DatasetVersion).all():
                            if dv.s3_key:
                                referenced_names.add(Path(dv.s3_key).name)
                            if dv.sha256:
                                referenced_names.add(f"{dv.sha256}.jsonl")
                            if dv.version_tag:
                                referenced_names.add(f"{dv.version_tag}.jsonl")
                        for fp in versions_dir.glob("*.jsonl"):
                            if fp.name not in referenced_names:
                                try:
                                    mtime = datetime.fromtimestamp(fp.stat().st_mtime, tz=timezone.utc)
                                    if mtime < cutoff:
                                        fp.unlink(missing_ok=True)
                                        pruned_snapshots += 1
                                except Exception as snap_err:
                                    logger.warning("Failed pruning snapshot %s: %s", fp, snap_err)
            except Exception as ex:
                logger.error("Storage cleanup task error: %s", ex)

        return {
            "pruned_runs": pruned_runs,
            "pruned_sessions": pruned_sessions,
            "pruned_snapshots": pruned_snapshots,
        }

    @app.task(bind=True, name="doctune.worker.celery_app.task_train_model")
    def task_train_model(self, run_id_or_spec: Any, method: Optional[str] = None, model_id: Optional[str] = None, config_dict: Optional[Dict[str, Any]] = None):
        """Execute QLoRA / LoRA / FFT training inside distributed worker with full artifact and run isolation."""
        import time
        import hashlib
        from doctune.pipeline.common import Config, get_run_artifacts_dir
        from doctune.db.session import SessionLocal
        from doctune.db.models import Run, Job, MetricPoint, Checkpoint, now_utc
        from doctune.services.storage_service import storage_service
        from doctune.services.queue_manager import queue_manager

        # Normalize task arguments (supports single JobSpec dict or positional args)
        if isinstance(run_id_or_spec, dict):
            spec = run_id_or_spec
            run_id = spec.get("run_id")
            method = spec.get("method", "qlora")
            model_id = spec.get("model_id", "meta-llama/Meta-Llama-3-8B-Instruct")
            cfg_dict = spec.get("config", {})
            resume_ckpt = spec.get("resume_checkpoint")
            dataset_version_id = spec.get("dataset_version_id")
            expected_dataset_sha256 = spec.get("dataset_sha256")
            job_id = spec.get("job_id")
            project_id = spec.get("project_id", "proj_default")
        else:
            run_id = str(run_id_or_spec)
            method = method or "qlora"
            model_id = model_id or "meta-llama/Meta-Llama-3-8B-Instruct"
            cfg_dict = config_dict or {}
            resume_ckpt = cfg_dict.get("resume_checkpoint")
            dataset_version_id = cfg_dict.get("dataset_version_id")
            expected_dataset_sha256 = cfg_dict.get("dataset_sha256")
            job_id = None
            project_id = cfg_dict.get("project_id", "proj_default")

        worker_hostname = self.request.hostname or "celery-worker"
        db = SessionLocal()

        # Update Run and Job records to RUNNING
        run = db.query(Run).filter(Run.id == run_id).first()
        if run:
            run.status = "RUNNING"
            run.started_at = now_utc()

        job = None
        if job_id:
            job = db.query(Job).filter(Job.id == job_id).first()
        if not job:
            job = db.query(Job).filter(Job.run_id == run_id).first()

        if job:
            job.status = "RUNNING"
            job.worker_id = worker_hostname
            job.celery_task_id = self.request.id
            job.started_at = now_utc()
            job.heartbeat_at = now_utc()

        db.commit()

        start_msg = f"--- [CELERY WORKER] Job {run_id} started on worker: {method.upper()} with base {model_id} (Host: {worker_hostname}) ---"
        publish_redis_event(f"run:{run_id}:stream", {
            "type": "log",
            "line": start_msg,
            "message": start_msg,
        })

        try:
            # 1. Prepare isolated per-run workspace directory (B-01)
            run_artifacts_dir = get_run_artifacts_dir(run_id)
            output_dir = run_artifacts_dir / "adapter"

            # Materialize config with isolated paths
            cfg = Config.from_dict(cfg_dict)
            cfg.run_id = run_id
            cfg.output_dir = run_artifacts_dir

            # 2. Resolve dataset version and verify SHA-256 integrity (B-02)
            ds_path = Path(cfg.dataset_path)
            if dataset_version_id or not ds_path.exists():
                s3_key = "private_docs.jsonl"
                if dataset_version_id:
                    try:
                        from doctune.services.dataset_version_service import dataset_version_service
                        v_meta = dataset_version_service.get_version(dataset_version_id)
                        s3_key = (v_meta.get("s3_key") if v_meta else None) or f"datasets/{dataset_version_id}.jsonl"
                    except Exception:
                        s3_key = f"datasets/{dataset_version_id}.jsonl"
                local_target = ds_path if ds_path.parent.exists() else (run_artifacts_dir / "dataset.jsonl")
                sync_msg = f"--- [STORAGE] Pulling dataset version from S3: {storage_service.bucket_datasets}/{s3_key} ---"
                publish_redis_event(f"run:{run_id}:stream", {"type": "log", "line": sync_msg, "message": sync_msg})
                storage_service.download_file(storage_service.bucket_datasets, s3_key, local_target)
                cfg.dataset_path = local_target
                ds_path = local_target

            # Verify SHA-256 hash if specified
            if ds_path.exists() and expected_dataset_sha256:
                h = hashlib.sha256()
                with open(ds_path, "rb") as f:
                    while chunk := f.read(65536):
                        h.update(chunk)
                actual_sha = h.hexdigest()
                if actual_sha != expected_dataset_sha256:
                    raise ValueError(
                        f"Dataset integrity failure for {ds_path.name}: "
                        f"expected SHA-256 {expected_dataset_sha256}, got {actual_sha}"
                    )
                publish_redis_event(f"run:{run_id}:stream", {
                    "type": "log",
                    "line": f"--- [SECURITY] Dataset SHA-256 verified: {actual_sha[:16]}... ---",
                })

            # 3. Route to unified training module (C-03)
            from doctune.pipeline.trainer.runner import run_training

            # 4. Celery Metric & Heartbeat & Cancellation Callback (B-08)
            cb_list = []
            try:
                from transformers import TrainerCallback

                class CeleryRunCallback(TrainerCallback):
                    def __init__(self, run_id_cb: str, job_id_cb: Optional[str]):
                        self.run_id = run_id_cb
                        self.job_id = job_id_cb
                        self.last_heartbeat = time.time()
                        self.cancelled = False

                    def on_log(self, args, state_hf, control, logs=None, **kwargs):
                        if logs and ("loss" in logs or "eval_loss" in logs):
                            try:
                                step = int(state_hf.global_step)
                                loss = float(logs["loss"]) if "loss" in logs else None
                                epoch = float(state_hf.epoch or 0.0)
                                eval_loss = float(logs["eval_loss"]) if "eval_loss" in logs else None

                                publish_redis_event(f"run:{self.run_id}:stream", {
                                    "type": "metric",
                                    "data": {
                                        "step": step,
                                        "loss": round(loss, 4) if loss is not None else None,
                                        "eval_loss": round(eval_loss, 4) if eval_loss is not None else None,
                                        "epoch": round(epoch, 4),
                                    },
                                })
                                mp = MetricPoint(
                                    run_id=self.run_id,
                                    step=step,
                                    epoch=epoch,
                                    loss=loss if loss is not None else (eval_loss if eval_loss is not None else 0.0),
                                    eval_loss=eval_loss,
                                )
                                db.add(mp)
                                db.commit()
                            except Exception as ex:
                                db.rollback()
                                logger.debug("Failed saving metric point: %s", ex)

                    def on_step_end(self, args, state_hf, control, **kwargs):
                        # Periodic worker heartbeat every 30s
                        now = time.time()
                        if now - self.last_heartbeat >= 30:
                            self.last_heartbeat = now
                            if self.job_id:
                                queue_manager.update_heartbeat(self.job_id, worker_id=worker_hostname)

                        # Check cooperative cancellation signal from Redis (B-08)
                        try:
                            r = get_redis_client()
                            if r and r.get(f"cancel:{self.run_id}"):
                                logger.warning("Cancellation signal received for run '%s'. Halting training.", self.run_id)
                                self.cancelled = True
                                control.should_training_stop = True
                                control.should_save = True
                        except Exception:
                            pass

                cb_list.append(CeleryRunCallback(run_id, job.id if job else None))
            except Exception as cb_err:
                logger.debug("Failed attaching Celery callback: %s", cb_err)

            # 5. Execute unified training
            run_training(
                cfg=cfg,
                method=method,
                callbacks=cb_list,
                resume_from_checkpoint=resume_ckpt,
                job_id=job.id if job else None,
            )

            # Check if training was cooperatively cancelled
            was_cancelled = any(getattr(cb, "cancelled", False) for cb in cb_list)
            if not was_cancelled:
                try:
                    r = get_redis_client()
                    if r and r.get(f"cancel:{run_id}"):
                        was_cancelled = True
                except Exception:
                    pass

            if was_cancelled:
                if run:
                    run.status = "ABORTED"
                    run.completed_at = now_utc()
                if job:
                    job.status = "CANCELLED"
                    job.finished_at = now_utc()
                db.commit()
                cancel_msg = f"--- [ABORTED] Training run {run_id} was cooperatively cancelled ---"
                publish_redis_event(f"run:{run_id}:stream", {
                    "type": "status",
                    "status": "ABORTED",
                    "line": cancel_msg,
                    "message": cancel_msg,
                })
                return {"status": "cancelled", "run_id": run_id}

            # 6. Upload isolated artifacts to S3 under runs/<run_id>/ (B-01)
            if output_dir.exists():
                upload_msg = f"--- [STORAGE] Uploading trained weights to S3: {storage_service.bucket_checkpoints}/runs/{run_id}/adapter ---"
                publish_redis_event(f"run:{run_id}:stream", {"type": "log", "line": upload_msg, "message": upload_msg})
                storage_service.upload_dir(output_dir, storage_service.bucket_checkpoints, s3_prefix=f"runs/{run_id}/adapter")

            # Finalize Run and Job status
            if run:
                run.status = "COMPLETED"
                run.completed_at = now_utc()
                if run.started_at:
                    st = run.started_at
                    ct = run.completed_at
                    if st.tzinfo is None and ct.tzinfo is not None:
                        st = st.replace(tzinfo=timezone.utc)
                    elif st.tzinfo is not None and ct.tzinfo is None:
                        ct = ct.replace(tzinfo=timezone.utc)
                    run.duration_sec = round((ct - st).total_seconds(), 1)

                if output_dir.exists():
                    sz = round(sum(f.stat().st_size for f in output_dir.glob("*") if f.is_file()) / (1024 * 1024), 2)
                    ckpt = Checkpoint(
                        id=f"ckpt_{run_id}",
                        project_id=project_id,
                        run_id=run_id,
                        name=f"{model_id.split('/')[-1]}-{method.upper()}",
                        adapter_type=method.lower(),
                        base_model=model_id,
                        disk_path=str(output_dir),
                        s3_bucket=storage_service.bucket_checkpoints,
                        s3_key=f"runs/{run_id}/adapter",
                        size_mb=sz,
                    )
                    db.add(ckpt)

            if job:
                job.status = "COMPLETED"
                job.finished_at = now_utc()

            db.commit()

            # Dispatch success webhook notification (H-05)
            try:
                from doctune.services.notification_service import notification_service
                import asyncio
                asyncio.run(notification_service.notify_job_status(
                    run_id=run_id,
                    project_id=project_id,
                    job_type=f"TRAINING_{method.upper()}",
                    status="COMPLETED",
                    details={"model_id": model_id, "duration_sec": run.duration_sec if run else None},
                ))
            except Exception as notif_ex:
                logger.debug("Failed sending success notification: %s", notif_ex)

            # Auto-eval follow-up job (D-03)
            auto_eval = True
            if job and job.spec_json:
                auto_eval = job.spec_json.get("auto_eval", True)
            if auto_eval:
                try:
                    queue_manager.enqueue({
                        "job_id": f"eval_{run_id}",
                        "run_id": f"eval_{run_id}",
                        "project_id": project_id,
                        "type": "EVAL",
                        "model_id": model_id,
                        "checkpoint_id": f"ckpt_{run_id}",
                        "auto_eval": True,
                    }, project_id=project_id)
                    logger.info("Auto-eval job enqueued for run %s", run_id)
                except Exception as eval_ex:
                    logger.warning("Failed enqueueing auto_eval: %s", eval_ex)

            done_msg = f"--- [COMPLETED] Training run {run_id} completed successfully in isolated directory: {output_dir} ---"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "COMPLETED",
                "line": done_msg,
                "message": done_msg,
            })
            return {"status": "success", "run_id": run_id, "output_dir": str(output_dir)}

        except Exception as e:
            db.rollback()
            logger.error("Training task failed for run '%s': %s", run_id, e)
            from doctune.pipeline.errors import classify_training_error
            diag = classify_training_error(e, {"model_id": model_id})
            err_code = diag.get("code", "EXECUTION_ERROR")
            err_title = diag.get("title", str(e))
            err_msg_body = diag.get("message", "")
            err_hint = diag.get("hint", "")
            parts = [f"[{err_code}] {err_title}"]
            if err_msg_body and err_msg_body != err_title:
                parts.append(err_msg_body)
            if err_hint:
                parts.append(f"Hint: {err_hint}")
            err_full = " — ".join(parts)

            if run:
                run.status = "FAILED"
                run.error_message = err_full
                run.completed_at = now_utc()
            if job:
                job.status = "FAILED"
                job.error_code = err_code
                job.error_details = diag
                job.error_message = err_full
                job.finished_at = now_utc()
            db.commit()

            # Dispatch failure webhook notification (H-05)
            try:
                from doctune.services.notification_service import notification_service
                import asyncio
                asyncio.run(notification_service.notify_job_status(
                    run_id=run_id,
                    project_id=project_id,
                    job_type=f"TRAINING_{method.upper()}",
                    status="FAILED",
                    details=diag,
                ))
            except Exception as notif_ex:
                logger.debug("Failed sending failure notification: %s", notif_ex)

            err_msg = f"--- [FAILED] {err_full} ---"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "FAILED",
                "error_code": err_code,
                "error_details": diag,
                "line": err_msg,
                "message": err_msg,
            })
            raise e
        finally:
            db.close()



    @app.task(
        bind=True,
        name="doctune.worker.celery_app.task_prepare_data",
        acks_late=True,
        reject_on_worker_lost=True,
    )
    def task_prepare_data(
        self,
        run_id: str,
        teacher_url: str = "",
        teacher_model: str = "",
        teacher_api_key: str = "",
        max_chunks: int = 3,
        chunk_size: int = 1000,
        overlap: int = 150,
        workers: int = 12,
        redact_pii: bool = True,
        pii_mode: str = "placeholder",
        dataset_name: str = "private_docs",
    ):
        import time
        start_time = time.time()
        start_str = datetime.now().strftime("%H:%M:%S")
        from doctune.pipeline.prepare_data import run_preparation, RAW_DOCS_DIR, DEFAULT_JSONL
        start_msg = f"[{start_str}] [CELERY] Worker task started for job {run_id} (Dataset: {dataset_name}, PII Redaction: {redact_pii})"
        publish_redis_event(f"run:{run_id}:stream", {
            "type": "log",
            "line": start_msg,
            "message": start_msg,
        })
        try:
            total_pairs = run_preparation(
                docs_dir=RAW_DOCS_DIR,
                output_file=DEFAULT_JSONL,
                teacher_url=teacher_url,
                teacher_model=teacher_model,
                teacher_api_key=teacher_api_key,
                max_chunks=max_chunks,
                chunk_size=chunk_size,
                overlap=overlap,
                max_workers=workers,
                redact_pii=redact_pii,
                pii_mode=pii_mode,
                dataset_name=dataset_name,
                run_id=run_id,
            )
            elapsed = round(time.time() - start_time, 2)
            done_str = datetime.now().strftime("%H:%M:%S")
            done_msg = f"[{done_str}] [COMPLETED] Job {run_id} finished in {elapsed}s | Wrote {total_pairs} instruction pairs"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "COMPLETED",
                "line": done_msg,
                "message": done_msg,
            })
            return {"status": "success", "run_id": run_id, "total_pairs": total_pairs, "duration_sec": elapsed}
        except Exception as e:
            logger.error("Data prep task failed: %s", e)
            err_msg = f"--- [FAILED] Data preparation error: {str(e)} ---"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "FAILED",
                "line": err_msg,
                "message": err_msg,
            })
            raise e


    @app.task(
        bind=True,
        name="doctune.worker.celery_app.task_merge_adapters",
        acks_late=True,
        reject_on_worker_lost=True,
    )
    def task_merge_adapters(self, run_id: str, adapter_dir: str, export_dir: str, model_id: str):
        """Execute adapter merge into base model inside distributed worker."""
        from doctune.pipeline.merge_adapters import run_merge
        from pathlib import Path
        from datetime import timezone
        from doctune.db.session import SessionLocal
        from doctune.db.models import Run, Checkpoint, now_utc
        from doctune.services.storage_service import storage_service

        db = SessionLocal() if SessionLocal else None
        run = db.query(Run).filter(Run.id == run_id).first() if db else None
        if run:
            run.status = "RUNNING"
            run.started_at = now_utc()
            db.commit()

        start_msg = f"--- [CELERY WORKER] Merging adapters from {adapter_dir} to {export_dir} ---"
        publish_redis_event(f"run:{run_id}:stream", {
            "type": "log",
            "line": start_msg,
            "message": start_msg,
        })
        try:
            ad_path = Path(adapter_dir)
            if not (ad_path / "adapter_config.json").exists():
                sync_msg = f"--- [STORAGE] Pulling adapter weights from S3: {storage_service.bucket_checkpoints}/{ad_path.name} ---"
                publish_redis_event(f"run:{run_id}:stream", {
                    "type": "log",
                    "line": sync_msg,
                    "message": sync_msg,
                })
                storage_service.download_dir(storage_service.bucket_checkpoints, ad_path.name, ad_path)

            run_merge(ad_path, Path(export_dir), model_id)
            done_msg = f"--- [COMPLETED] Adapters merged successfully to {export_dir} ---"

            exp_path = Path(export_dir)
            if exp_path.exists():
                upload_msg = f"--- [STORAGE] Uploading merged model to S3 bucket: {storage_service.bucket_merged}/merged_{run_id} ---"
                publish_redis_event(f"run:{run_id}:stream", {
                    "type": "log",
                    "line": upload_msg,
                    "message": upload_msg,
                })
                storage_service.upload_dir(exp_path, storage_service.bucket_merged, s3_prefix=f"merged_{run_id}")

            if db:
                if run:
                    run.status = "COMPLETED"
                    run.completed_at = now_utc()
                    if run.started_at:
                        st = run.started_at
                        ct = run.completed_at
                        if st.tzinfo is None and ct.tzinfo is not None:
                            st = st.replace(tzinfo=timezone.utc)
                        elif st.tzinfo is not None and ct.tzinfo is None:
                            ct = ct.replace(tzinfo=timezone.utc)
                        run.duration_sec = round((ct - st).total_seconds(), 1)

                sz = round(sum(f.stat().st_size for f in exp_path.glob("*") if f.is_file()) / (1024 * 1024), 2) if exp_path.exists() else 0.0
                ckpt = Checkpoint(
                    id=f"ckpt_{run_id}",
                    run_id=run_id,
                    name=f"merged-{exp_path.name}",
                    adapter_type="merged",
                    base_model=model_id,
                    disk_path=str(export_dir),
                    s3_bucket=storage_service.bucket_merged,
                    s3_key=f"merged_{run_id}",
                    size_mb=sz,
                )
                db.add(ckpt)
                db.commit()

            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "COMPLETED",
                "line": done_msg,
                "message": done_msg,
            })
            return {"status": "success", "run_id": run_id, "export_dir": export_dir}
        except Exception as e:
            logger.error("Merge task failed: %s", e)
            if db:
                db.rollback()
            if db and run:
                run.status = "FAILED"
                run.error_message = str(e)
                run.completed_at = now_utc()
                db.commit()

            err_msg = f"--- [FAILED] Adapter merge error: {str(e)} ---"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "FAILED",
                "line": err_msg,
                "message": err_msg,
            })
            raise e
        finally:
            if db:
                db.close()


    @app.task(
        bind=True,
        name="doctune.worker.celery_app.task_export_gguf",
        acks_late=True,
        reject_on_worker_lost=True,
    )
    def task_export_gguf(self, run_id: str, model_dir: str, export_dir: str, model_name: str, quantization: str):
        """Execute GGUF model conversion and Ollama Modelfile generation inside distributed worker."""
        from doctune.pipeline.export_gguf import run_conversion
        from pathlib import Path
        from doctune.services.storage_service import storage_service

        start_msg = f"--- [CELERY WORKER] GGUF conversion started for {model_name} ({quantization}) ---"
        publish_redis_event(f"run:{run_id}:stream", {
            "type": "log",
            "line": start_msg,
            "message": start_msg,
        })
        try:
            m_path = Path(model_dir)
            e_path = Path(export_dir)
            res = run_conversion(m_path, e_path, model_name, quantization)

            # Upload to MinIO merged / checkpoints bucket if storage enabled
            if e_path.exists():
                upload_msg = f"--- [STORAGE] Uploading GGUF package to S3: {storage_service.bucket_merged}/gguf_{run_id} ---"
                publish_redis_event(f"run:{run_id}:stream", {
                    "type": "log",
                    "line": upload_msg,
                    "message": upload_msg,
                })
                storage_service.upload_dir(e_path, storage_service.bucket_merged, s3_prefix=f"gguf_{run_id}")

            done_msg = f"--- [COMPLETED] GGUF model & Modelfile exported to {export_dir} ---"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "COMPLETED",
                "line": done_msg,
                "message": done_msg,
            })
            return res
        except Exception as e:
            logger.error("GGUF export failed: %s", e)
            err_msg = f"--- [FAILED] GGUF export error: {str(e)} ---"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "FAILED",
                "line": err_msg,
                "message": err_msg,
            })
            raise e


    @app.task(bind=True, name="doctune.worker.celery_app.task_train_dpo")
    def task_train_dpo(self, run_id: str, model_id: str, dataset_path: str, output_dir: str, beta: float, lr: float, epochs: int):
        """Execute DPO preference alignment fine-tuning inside distributed worker."""
        from doctune.pipeline.common import Config
        from doctune.pipeline.train_dpo import train_dpo
        from pathlib import Path
        from doctune.db.session import SessionLocal
        from doctune.db.models import Run, MetricPoint, now_utc
        from doctune.services.storage_service import storage_service

        db = SessionLocal() if SessionLocal else None
        run = db.query(Run).filter(Run.id == run_id).first() if db else None
        if run:
            run.status = "RUNNING"
            run.started_at = now_utc()
            db.commit()

        start_msg = f"--- [CELERY WORKER] DPO preference training {run_id} started (Base: {model_id}, Beta: {beta}) ---"
        publish_redis_event(f"run:{run_id}:stream", {
            "type": "log",
            "line": start_msg,
            "message": start_msg,
        })
        try:
            cfg = Config.load()
            cfg.model_id = model_id
            cfg.learning_rate_lora = lr
            cfg.num_train_epochs = epochs

            cb_list = []
            try:
                from transformers import TrainerCallback

                class CeleryDPOCallback(TrainerCallback):
                    def on_log(self, args, state_hf, control, logs=None, **kwargs):
                        if logs and ("loss" in logs or "eval_loss" in logs):
                            try:
                                step = int(state_hf.global_step)
                                loss = float(logs["loss"]) if "loss" in logs else None
                                eval_loss = float(logs["eval_loss"]) if "eval_loss" in logs else None
                                epoch = float(state_hf.epoch or 0.0)
                                publish_redis_event(f"run:{run_id}:stream", {
                                    "type": "metric",
                                    "data": {
                                        "step": step,
                                        "loss": round(loss, 4) if loss is not None else None,
                                        "eval_loss": round(eval_loss, 4) if eval_loss is not None else None,
                                        "epoch": round(epoch, 4),
                                    },
                                })
                                if db:
                                    mp = MetricPoint(
                                        run_id=run_id,
                                        step=step,
                                        epoch=epoch,
                                        loss=loss if loss is not None else (eval_loss if eval_loss is not None else 0.0),
                                        eval_loss=eval_loss,
                                    )
                                    db.add(mp)
                                    db.commit()
                            except Exception as ex:
                                if db:
                                    db.rollback()
                                logger.debug("Failed saving DPO metric point: %s", ex)
                cb_list.append(CeleryDPOCallback())
            except Exception:
                pass

            out_p = train_dpo(
                cfg=cfg,
                dataset_path=Path(dataset_path),
                output_dir=Path(output_dir),
                beta=beta,
                learning_rate=lr,
                num_train_epochs=epochs,
                callbacks=cb_list,
            )

            # Upload to S3 checkpoints
            if out_p.exists():
                storage_service.upload_dir(out_p, storage_service.bucket_checkpoints, s3_prefix=f"dpo_{run_id}")

            if db and run:
                run.status = "COMPLETED"
                run.completed_at = now_utc()
                db.commit()

            done_msg = f"--- [COMPLETED] DPO preference training finished successfully ({out_p}) ---"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "COMPLETED",
                "line": done_msg,
                "message": done_msg,
            })
            return {"status": "success", "run_id": run_id, "output_dir": str(out_p)}
        except Exception as e:
            logger.error("DPO training task failed: %s", e)
            if db:
                db.rollback()
            if db and run:
                run.status = "FAILED"
                run.error_message = str(e)
                run.completed_at = now_utc()
                db.commit()
            err_msg = f"--- [FAILED] DPO training error: {str(e)} ---"
            publish_redis_event(f"run:{run_id}:stream", {
                "type": "status",
                "status": "FAILED",
                "line": err_msg,
                "message": err_msg,
            })
            raise e
        finally:
            if db:
                db.close()


    @app.task(
        bind=True,
        name="doctune.worker.celery_app.task_download_model",
        acks_late=True,
        reject_on_worker_lost=True,
    )
    def task_download_model(self, model_id: str):
        """Pre-download model weights and tokenizer into the shared Hugging Face cache."""
        import os
        from doctune.services.config_service import config_service

        settings = config_service.get_settings()
        raw_token = (settings.get("huggingface", {}).get("token") or os.getenv("HF_TOKEN") or "").strip()
        token = raw_token if raw_token else None

        start_msg = f"--- [CELERY WORKER] Initiating pre-download of base model: {model_id} ---"
        publish_redis_event(f"download:{model_id}", {
            "type": "log",
            "status": "DOWNLOADING",
            "progress": 20,
            "line": start_msg,
            "message": start_msg,
        })

        try:
            try:
                from huggingface_hub import snapshot_download
                publish_redis_event(f"download:{model_id}", {
                    "type": "log",
                    "status": "DOWNLOADING",
                    "progress": 40,
                    "line": f"Downloading full snapshot of {model_id} via huggingface_hub...",
                    "message": f"Downloading full snapshot of {model_id} via huggingface_hub...",
                })
                snapshot_download(repo_id=model_id, token=token)
            except ImportError:
                from transformers import AutoTokenizer, AutoModelForCausalLM
                AutoTokenizer.from_pretrained(model_id, token=token, trust_remote_code=False)
                publish_redis_event(f"download:{model_id}", {
                    "type": "log",
                    "status": "DOWNLOADING",
                    "progress": 60,
                    "line": "Tokenizer cached successfully. Downloading model weights...",
                    "message": "Tokenizer cached successfully. Downloading model weights...",
                })
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    token=token,
                    trust_remote_code=False,
                    low_cpu_mem_usage=True,
                )
                del model
                import gc
                gc.collect()

            done_msg = f"--- [COMPLETED] Model {model_id} downloaded and cached on disk ---"
            publish_redis_event(f"download:{model_id}", {
                "type": "status",
                "status": "COMPLETED",
                "progress": 100,
                "line": done_msg,
                "message": done_msg,
            })
            return {"status": "success", "model_id": model_id}
        except Exception as e:
            logger.error("Model download task failed for %s: %s", model_id, e)
            err_msg = f"--- [FAILED] Model download failed: {str(e)} ---"
            publish_redis_event(f"download:{model_id}", {
                "type": "status",
                "status": "FAILED",
                "progress": 0,
                "error": str(e),
                "line": err_msg,
            })
            raise e

    @app.task(
        bind=True,
        name="doctune.worker.celery_app.task_build_rag_index",
        acks_late=True,
        reject_on_worker_lost=True,
    )
    def task_build_rag_index(self, project_id: Optional[str] = "proj_default"):
        """Background Celery task parsing all enterprise documents and building embedded ChromaDB index."""
        from doctune.services.rag_service import rag_service

        now_str = datetime.now().strftime("%H:%M:%S")
        start_msg = f"[{now_str}] [INFO] [RAG INDEX] Starting document parsing and vector embedding generation..."
        publish_redis_event(f"rag_index:{project_id}", {
            "type": "status",
            "status": "RUNNING",
            "progress": 5,
            "message": start_msg,
            "line": start_msg,
        })

        def progress_cb(data):
            t_str = datetime.now().strftime("%H:%M:%S")
            curr = data.get("current", 0)
            tot = max(1, data.get("total", 1))
            pct = 10 + int((curr / tot) * 85)
            log_msg = f"[{t_str}] [INFO] [RAG INDEX] [{curr}/{tot}] Chunking & embedding {data.get('file')} ({data.get('chunks')} chunks)..."
            publish_redis_event(f"rag_index:{project_id}", {
                "type": "progress",
                "status": "RUNNING",
                "progress": pct,
                "current": curr,
                "total": tot,
                "file": data.get("file"),
                "chunks": data.get("chunks"),
                "message": log_msg,
                "line": log_msg,
            })

        try:
            res = rag_service.build_index(project_id=project_id, progress_callback=progress_cb)
            t_str = datetime.now().strftime("%H:%M:%S")
            done_msg = f"[{t_str}] [SUCCESS] [RAG INDEX] {res.get('message', 'Vector indexing complete.')}"
            publish_redis_event(f"rag_index:{project_id}", {
                "type": "status",
                "status": "COMPLETED",
                "progress": 100,
                "message": done_msg,
                "line": done_msg,
                "total_chunks": res.get("total_chunks", 0),
                "total_documents": res.get("total_documents", 0),
                "snapshot": res.get("snapshot"),
            })
            return res
        except Exception as e:
            logger.error("RAG indexing task error: %s", e)
            t_str = datetime.now().strftime("%H:%M:%S")
            err_msg = f"[{t_str}] [DANGER] [RAG INDEX] Vector indexing failed: {str(e)}"
            publish_redis_event(f"rag_index:{project_id}", {
                "type": "status",
                "status": "FAILED",
                "progress": 0,
                "error": str(e),
                "message": err_msg,
                "line": err_msg,
            })
            raise e



