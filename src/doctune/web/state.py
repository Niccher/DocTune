"""
web/state.py
------------
In-memory and database-synchronized application state.
Provides WebSocket broadcasting, real-time log streaming, and dynamic
job querying across Celery workers without single-process concurrency gating.
"""

import os
import json
import time
import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any, List, Set
from fastapi import WebSocket

from doctune.db.session import SessionLocal, HAS_SQLALCHEMY
from doctune.db.models import Job, Run, MetricPoint

logger = logging.getLogger("doctune.state")

MAX_LOSS_HISTORY = 2000
REDIS_LOSS_HISTORY_KEY = "doctune:state:loss_history"

_redis_client = None


def _get_redis_client():
    """Return a lazily initialized shared Redis client when REDIS_URL is set."""
    global _redis_client
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        return None
    if _redis_client is not None:
        return _redis_client
    try:
        import redis
        _redis_client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
        )
        return _redis_client
    except Exception as ex:
        logger.debug("Redis unavailable for state persistence: %s", ex)
        return None


class JobType(str, Enum):
    DATA_PREP = "DATA_PREP"
    TRAINING = "TRAINING"
    TRAINING_QLORA = "TRAINING_QLORA"
    TRAINING_LORA = "TRAINING_LORA"
    TRAINING_FFT = "TRAINING_FFT"
    EVAL = "EVAL"
    MERGE = "MERGE"
    GGUF_EXPORT = "GGUF_EXPORT"
    EXPORT_GGUF = "EXPORT_GGUF"
    DEPLOY = "DEPLOY"


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ABORTED = "ABORTED"
    CANCELLED = "CANCELLED"


def format_duration(duration_sec: float) -> str:
    """Format duration in seconds into human-readable HHh MMm SSs or MMm SSs string."""
    d = max(0, int(duration_sec))
    hours = d // 3600
    minutes = (d % 3600) // 60
    seconds = d % 60
    if hours > 0:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    elif minutes > 0:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


@dataclass
class JobInfo:
    job_id: str
    job_type: JobType
    status: JobStatus = JobStatus.RUNNING
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    pid: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        duration = max(0.0, (self.end_time or time.time()) - self.start_time)
        import datetime
        dt = datetime.datetime.fromtimestamp(self.start_time, tz=datetime.timezone.utc)
        started_at_str = dt.strftime("%I:%M:%S %p UTC")

        return {
            "job_id": self.job_id,
            "job_type": self.job_type.value,
            "status": self.status.value,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_sec": round(duration, 1),
            "duration_formatted": format_duration(duration),
            "started_at_str": started_at_str,
            "started_at_iso": dt.isoformat(),
            "pid": self.pid,
            "metadata": self.metadata,
        }


class AppState:
    def __init__(self):
        self._local_job: Optional[JobInfo] = None
        self.gpu_lock = asyncio.Lock()
        self.log_buffer: deque = deque(maxlen=1000)
        self.loss_history: List[Dict[str, Any]] = []
        self.ws_clients: Set[WebSocket] = set()
        self.recent_jobs: List[Dict[str, Any]] = []

    @property
    def active_job(self) -> Optional[JobInfo]:
        """
        Dynamically query active jobs from PostgreSQL to ensure multi-worker
        and reboot awareness. Falls back to local subprocess tracker.
        """
        if self._local_job and self._local_job.status == JobStatus.RUNNING:
            return self._local_job

        if HAS_SQLALCHEMY and SessionLocal:
            try:
                with SessionLocal() as db:
                    active = db.query(Job).filter(Job.status.in_(["RUNNING", "ASSIGNED"])).order_by(Job.started_at.desc()).first()
                    if active:
                        start_ts = active.started_at.timestamp() if active.started_at else active.queued_at.timestamp()
                        # Resolve JobType enum
                        try:
                            j_type = JobType(active.type)
                        except Exception:
                            j_type = JobType.TRAINING_QLORA

                        return JobInfo(
                            job_id=active.id,
                            job_type=j_type,
                            status=JobStatus.RUNNING,
                            start_time=start_ts,
                            metadata=active.spec_json or {},
                        )
            except Exception as ex:
                logger.debug("Failed querying active_job from DB: %s", ex)

        return None

    @active_job.setter
    def active_job(self, value: Optional[JobInfo]):
        self._local_job = value

    def set_job(self, job_type: JobType, pid: Optional[int] = None, metadata: Optional[Dict[str, Any]] = None) -> JobInfo:
        """Register a local job execution."""
        meta = metadata or {}
        job_id = meta.get("job_id") or meta.get("run_id") or f"{job_type.value.lower()}_{int(time.time())}"
        job = JobInfo(
            job_id=job_id,
            job_type=job_type,
            status=JobStatus.RUNNING,
            pid=pid,
            metadata=meta,
        )
        self._local_job = job
        self.log_buffer.clear()
        self.loss_history.clear()
        rc = _get_redis_client()
        if rc is not None:
            try:
                rc.delete(REDIS_LOSS_HISTORY_KEY)
            except Exception as ex:
                logger.debug("Failed clearing Redis loss history: %s", ex)
        return job

    def finish_job(self, status: JobStatus):
        """Mark local job finished."""
        if self._local_job:
            self._local_job.status = status
            self._local_job.end_time = time.time()
            self.recent_jobs.insert(0, self._local_job.to_dict())
            if len(self.recent_jobs) > 20:
                self.recent_jobs.pop()
            self._local_job = None

    def _load_loss_history_from_redis(self) -> Optional[List[Dict[str, Any]]]:
        rc = _get_redis_client()
        if rc is None:
            return None
        try:
            raw_items = rc.lrange(REDIS_LOSS_HISTORY_KEY, -MAX_LOSS_HISTORY, -1)
            if not raw_items:
                return None
            return [json.loads(item) for item in raw_items]
        except Exception as ex:
            logger.debug("Failed reading loss history from Redis: %s", ex)
            return None

    async def connect_ws(self, ws: WebSocket):
        await ws.accept()
        self.ws_clients.add(ws)

        redis_history = self._load_loss_history_from_redis()
        loss_history = redis_history if redis_history is not None else list(self.loss_history)

        init_payload = {
            "type": "init",
            "active_job": self.active_job.to_dict() if self.active_job else None,
            "logs": list(self.log_buffer),
            "loss_history": loss_history,
        }
        await ws.send_json(init_payload)

    def disconnect_ws(self, ws: WebSocket):
        self.ws_clients.discard(ws)

    async def broadcast_ws(self, payload: Dict[str, Any]):
        if not self.ws_clients:
            return

        dead_clients = set()
        for ws in list(self.ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead_clients.add(ws)

        for ws in dead_clients:
            self.ws_clients.discard(ws)

    async def add_log(self, line: str):
        self.log_buffer.append(line)
        await self.broadcast_ws({"type": "log", "line": line})

    async def add_loss_point(
        self,
        step: int,
        loss: float | None = None,
        epoch: float = 0.0,
        eval_loss: float | None = None,
        tokens_per_sec: float | None = None,
        vram_gb: float | None = None,
    ) -> Dict[str, Any]:
        """Append a bounded telemetry metric point, persist to Redis if available, and broadcast over WS."""
        point: Dict[str, Any] = {
            "step": int(step),
            "loss": round(float(loss), 4) if loss is not None else None,
            "epoch": round(float(epoch), 4),
        }
        if eval_loss is not None:
            point["eval_loss"] = round(float(eval_loss), 4)
        if tokens_per_sec is not None:
            point["tokens_per_sec"] = round(float(tokens_per_sec), 2)
        if vram_gb is not None:
            point["vram_gb"] = round(float(vram_gb), 2)

        self.loss_history.append(point)
        if len(self.loss_history) > MAX_LOSS_HISTORY:
            del self.loss_history[:-MAX_LOSS_HISTORY]

        rc = _get_redis_client()
        if rc is not None:
            try:
                pipe = rc.pipeline()
                pipe.rpush(REDIS_LOSS_HISTORY_KEY, json.dumps(point))
                pipe.ltrim(REDIS_LOSS_HISTORY_KEY, -MAX_LOSS_HISTORY, -1)
                pipe.expire(REDIS_LOSS_HISTORY_KEY, 86400)
                pipe.execute()
            except Exception as ex:
                logger.debug("Failed persisting loss point to Redis: %s", ex)

        await self.broadcast_ws({"type": "metric", "data": point})
        return point

    def rehydrate_from_db(self):
        """Rehydrate state on system startup and reconcile stale orphaned tasks."""
        if not HAS_SQLALCHEMY or not SessionLocal:
            return

        try:
            from doctune.services.queue_manager import queue_manager
            # Use a safe timeout so web restarts never kill healthy running Celery jobs
            queue_manager.reconcile_orphan_jobs(timeout_sec=300)

            with SessionLocal() as db:
                runs = db.query(Run).order_by(Run.created_at.desc()).limit(20).all()
                rehydrated = []
                for r in runs:
                    start_ts = r.started_at.timestamp() if r.started_at else (r.created_at.timestamp() if r.created_at else time.time())
                    end_ts = r.completed_at.timestamp() if r.completed_at else None
                    duration = r.duration_sec if r.duration_sec is not None else ((end_ts or time.time()) - start_ts)
                    rehydrated.append({
                        "job_id": r.id,
                        "run_id": r.id,
                        "job_type": r.job_type,
                        "status": r.status,
                        "start_time": start_ts,
                        "end_time": end_ts,
                        "duration_sec": round(duration, 1),
                        "duration_formatted": format_duration(duration),
                        "started_at_str": time.strftime("%I:%M:%S %p UTC", time.gmtime(start_ts)),
                        "pid": r.pid,
                        "metadata": {
                            "method": r.method,
                            "model_id": r.model_id,
                            "error_message": r.error_message,
                            "mode": r.mode,
                        },
                    })
                self.recent_jobs = rehydrated

                redis_history = self._load_loss_history_from_redis()
                if redis_history:
                    self.loss_history = redis_history[-MAX_LOSS_HISTORY:]
                else:
                    latest_training = db.query(Run).filter(
                        Run.job_type.in_(["TRAINING", "TRAINING_QLORA", "TRAINING_LORA", "TRAINING_FFT"])
                    ).order_by(Run.created_at.desc()).first()

                    if latest_training:
                        metrics = db.query(MetricPoint).filter(
                            MetricPoint.run_id == latest_training.id
                        ).order_by(MetricPoint.step.asc()).all()
                        self.loss_history = [
                            {
                                "step": m.step,
                                "loss": round(m.loss, 4) if m.loss is not None else None,
                                "epoch": round(m.epoch or 0.0, 4),
                                **({"eval_loss": round(m.eval_loss, 4)} if m.eval_loss is not None else {}),
                            }
                            for m in metrics[-MAX_LOSS_HISTORY:]
                        ]
        except Exception as ex:
            logger.debug("State rehydration exception: %s", ex)


# Global singleton instance
state = AppState()
