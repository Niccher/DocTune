"""
web/services/deployment_service.py
----------------------------------
One-click model checkpoint deployment service.
Manages serving instances, backend assignment (llama.cpp default), and endpoint lifecycle.
"""

import os
import time
import subprocess
import logging
from typing import Dict, Any, List
from pathlib import Path
import httpx

from doctune.pipeline.common import Config
from doctune.db.session import SessionLocal
from doctune.db.models import Checkpoint
from doctune.services.inference.manager import inference_manager

logger = logging.getLogger("doctune.deployment")


class DeploymentService:
    """Manages active serving deployments for fine-tuned checkpoints."""

    def __init__(self):
        self._deployments: Dict[str, Dict[str, Any]] = {}
        self._processes: Dict[str, subprocess.Popen] = {}

    @staticmethod
    def _probe_llamacpp(endpoint: str, timeout: float = 2.0) -> tuple[bool, str]:
        """Verify llama-server /health endpoint is reachable."""
        url = f"{endpoint.rstrip('/')}/health"
        try:
            resp = httpx.get(url, timeout=timeout)
            if resp.status_code == 200:
                return True, "ok"
            return False, f"llama-server returned HTTP {resp.status_code}"
        except Exception as e:
            return False, f"llama-server unreachable at {url}: {e}"

    @staticmethod
    def _probe_ollama(endpoint: str, timeout: float = 2.0) -> tuple[bool, str]:
        """Verify Ollama API /api/tags endpoint is reachable."""
        url = f"{endpoint.rstrip('/')}/api/tags"
        try:
            resp = httpx.get(url, timeout=timeout)
            if resp.status_code == 200:
                return True, "ok"
            return False, f"Ollama returned HTTP {resp.status_code}"
        except Exception as e:
            return False, f"Ollama unreachable at {url}: {e}"

    def list_deployments(self) -> List[Dict[str, Any]]:
        """List active and historical model deployments with live backend health status."""
        cfg = Config.load()
        results = list(self._deployments.values())

        # Include default base model deployment with real health check
        if not any(d.get("id") == "dep_base_default" for d in results):
            ep = inference_manager.llamacpp.endpoint
            healthy, detail = self._probe_llamacpp(ep, timeout=1.0)
            results.append({
                "id": "dep_base_default",
                "name": f"Base Model ({cfg.model_id})",
                "backend": "llama.cpp",
                "endpoint": ep,
                "status": "RUNNING" if healthy else "UNREACHABLE",
                "health_detail": detail,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "checkpoint_id": None,
                "adapter_type": "base",
            })

        return results

    def deploy_checkpoint(
        self,
        checkpoint_id: str,
        backend_type: str = "llama.cpp",
        port: int = 8080,
    ) -> Dict[str, Any]:
        """
        Deploy a registered checkpoint for active inference serving.
        Verifies target Ollama / llama-server backend reachability and registers the model;
        returns ERROR status with diagnostic message if the backend is unreachable.
        """
        ckpt = None
        if SessionLocal:
            with SessionLocal() as db:
                ckpt = db.query(Checkpoint).filter(Checkpoint.id == checkpoint_id).first()

        if not ckpt and not Path(checkpoint_id).exists():
            raise ValueError(f"Checkpoint not found: {checkpoint_id}")

        dep_id = f"dep_{checkpoint_id}_{int(time.time())}"
        name = ckpt.name if ckpt else Path(checkpoint_id).name
        disk_path = ckpt.disk_path if ckpt else str(checkpoint_id)
        adapter_type = ckpt.adapter_type if ckpt else "lora"
        backend_norm = (backend_type or "llama.cpp").strip().lower()

        if backend_norm == "ollama":
            endpoint = os.getenv("OLLAMA_HOST") or f"http://127.0.0.1:{port or 11434}"
            healthy, detail = self._probe_ollama(endpoint)
            status = "RUNNING" if healthy else "ERROR"
            error_msg = None if healthy else detail

            if healthy and disk_path:
                modelfile_path = Path(disk_path)
                if modelfile_path.is_file():
                    modelfile_path = modelfile_path.parent / "Modelfile"
                else:
                    modelfile_path = modelfile_path / "Modelfile"
                if modelfile_path.exists():
                    try:
                        modelfile_text = modelfile_path.read_text(encoding="utf-8")
                        safe_tag = "".join(c for c in name.lower().replace(" ", "-") if c.isalnum() or c in ("-", ".", ":")) or "doctune-model"
                        resp = httpx.post(
                            f"{endpoint.rstrip('/')}/api/create",
                            json={"name": safe_tag, "modelfile": modelfile_text, "stream": False},
                            timeout=30.0,
                        )
                        if resp.status_code >= 400:
                            status = "ERROR"
                            error_msg = f"Ollama model registration failed (HTTP {resp.status_code}): {resp.text[:200]}"
                    except Exception as reg_err:
                        status = "ERROR"
                        error_msg = f"Ollama model registration error: {reg_err}"
        else:
            endpoint = f"http://127.0.0.1:{port}"
            healthy, detail = self._probe_llamacpp(endpoint)
            status = "RUNNING" if healthy else "ERROR"
            error_msg = None if healthy else detail

        deployment_info: Dict[str, Any] = {
            "id": dep_id,
            "checkpoint_id": checkpoint_id,
            "name": name,
            "backend": backend_type,
            "adapter_type": adapter_type,
            "disk_path": disk_path,
            "port": port,
            "endpoint": endpoint,
            "status": status,
            "deployed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if error_msg:
            deployment_info["error"] = error_msg
            logger.warning("Deployment %s failed health/registration check: %s", dep_id, error_msg)
        else:
            logger.info("Deployed checkpoint %s on backend %s at %s", checkpoint_id, backend_type, endpoint)

        self._deployments[dep_id] = deployment_info
        return deployment_info

    def undeploy_checkpoint(self, deployment_id: str) -> bool:
        """Stop and remove an active model deployment, unloading Ollama VRAM if applicable."""
        if deployment_id in self._processes:
            proc = self._processes.pop(deployment_id)
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)

        if deployment_id in self._deployments:
            dep = self._deployments[deployment_id]
            if str(dep.get("backend", "")).lower() == "ollama" and dep.get("endpoint"):
                try:
                    safe_tag = "".join(c for c in str(dep.get("name", "")).lower().replace(" ", "-") if c.isalnum() or c in ("-", ".", ":"))
                    if safe_tag:
                        httpx.post(
                            f"{str(dep['endpoint']).rstrip('/')}/api/generate",
                            json={"model": safe_tag, "keep_alive": 0},
                            timeout=5.0,
                        )
                except Exception as ex:
                    logger.debug("Ollama unload request skipped for %s: %s", deployment_id, ex)
            dep["status"] = "STOPPED"
            return True
        return False


deployment_service = DeploymentService()
