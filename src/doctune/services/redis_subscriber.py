"""
web/services/redis_subscriber.py
--------------------------------
Asynchronous Redis Pub/Sub subscriber that bridges real-time distributed
telemetry events from Celery workers into FastAPI AppState and WebSockets.
"""

import os
import json
import logging
import asyncio
from typing import Optional

from doctune.web.state import state, JobStatus

logger = logging.getLogger("doctune.redis_subscriber")

_subscriber_task: Optional[asyncio.Task] = None


async def _subscriber_loop(redis_url: str):
    try:
        import redis.asyncio as aioredis
    except ImportError:
        logger.debug("redis.asyncio not installed; skipping Redis Pub/Sub subscriber.")
        return

    logger.info("Starting Redis Pub/Sub telemetry subscriber loop on: %s", redis_url)

    while True:
        client = None
        try:
            client = aioredis.from_url(redis_url, decode_responses=True, socket_connect_timeout=3.0)
            pubsub = client.pubsub()
            await pubsub.psubscribe("run:*:stream", "download:*", "rag_index:*")
            logger.info("Successfully subscribed to Redis patterns: run:*:stream, download:*, rag_index:*")

            async for message in pubsub.listen():
                if message.get("type") == "pmessage":
                    raw_data = message.get("data")
                    if not raw_data or not isinstance(raw_data, str):
                        continue
                    try:
                        payload = json.loads(raw_data)
                        channel = str(message.get("channel", ""))

                        # Handle background model download events
                        if channel.startswith("download:"):
                            dl_model_id = channel.split("download:", 1)[1]
                            from doctune.services.hf_model_service import hf_model_service
                            hf_model_service.update_download_task(dl_model_id, payload)
                            continue

                        # Handle background RAG vector indexing events
                        if channel.startswith("rag_index:"):
                            proj_id = channel.split("rag_index:", 1)[1]
                            from doctune.services.rag_service import rag_service
                            rag_service.update_indexing_progress(proj_id, **payload)
                            line = payload.get("line") or payload.get("message", "")
                            if line:
                                await state.add_log(line)
                            continue

                        msg_type = payload.get("type")

                        if msg_type == "log":
                            line = payload.get("line") or payload.get("message", "")
                            if line:
                                await state.add_log(line)

                        elif msg_type == "metric":
                            data = payload.get("data", {})
                            step = int(data.get("step", 0))
                            raw_loss = data.get("loss")
                            loss = float(raw_loss) if raw_loss is not None else None
                            epoch = float(data.get("epoch", 0.0))
                            raw_eval = data.get("eval_loss")
                            eval_loss = float(raw_eval) if raw_eval is not None else None
                            raw_tps = data.get("tokens_per_sec")
                            tps = float(raw_tps) if raw_tps is not None else None
                            raw_vram = data.get("vram_gb")
                            vram_gb = float(raw_vram) if raw_vram is not None else None
                            await state.add_loss_point(
                                step=step,
                                loss=loss,
                                epoch=epoch,
                                eval_loss=eval_loss,
                                tokens_per_sec=tps,
                                vram_gb=vram_gb,
                            )

                        elif msg_type == "status":
                            st = payload.get("status")
                            msg = payload.get("message")
                            if msg:
                                await state.add_log(msg)
                            if st == "COMPLETED":
                                state.finish_job(JobStatus.COMPLETED)
                            elif st in ("FAILED", "ABORTED"):
                                state.finish_job(JobStatus.FAILED)

                    except Exception as parse_err:
                        logger.debug("Failed parsing telemetry event payload: %s", parse_err)

        except asyncio.CancelledError:
            logger.info("Redis Pub/Sub subscriber task cancelled.")
            break
        except Exception as e:
            logger.debug("Redis subscriber connection dropped (%s). Retrying in 5s...", e)
            await asyncio.sleep(5)
        finally:
            if client:
                try:
                    await client.close()
                except Exception:
                    pass


def start_redis_subscriber() -> Optional[asyncio.Task]:
    """Launch the background Redis subscriber task if configured."""
    global _subscriber_task
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        return None

    if _subscriber_task is None or _subscriber_task.done():
        _subscriber_task = asyncio.create_task(_subscriber_loop(redis_url))
    return _subscriber_task


async def stop_redis_subscriber():
    """Cancel and await termination of the Redis subscriber task."""
    global _subscriber_task
    if _subscriber_task and not _subscriber_task.done():
        _subscriber_task.cancel()
        try:
            await _subscriber_task
        except asyncio.CancelledError:
            pass
        _subscriber_task = None
