"""Background ingest worker (arq over Redis).

Run: uv run videorag worker

The API only records a job in SQLite and puts its id on the Redis queue; this process does the
slow work (download, Whisper, embedding) and writes progress back to SQLite, where the API reads
it for GET /jobs/{id}. Jobs run one at a time: transcription already uses the whole GPU.
"""

import asyncio
import traceback
from typing import ClassVar, Protocol

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from redis.exceptions import RedisError

from videorag.config import get_settings
from videorag.db import DB
from videorag.pipeline import run_ingest

JOB_TIMEOUT_S = 3 * 60 * 60  # a 1.5 h video takes ~5 min on an M3; leave room for slow downloads


async def ingest_video(ctx: dict, job_id: str, source: str) -> str:
    db: DB = ctx["db"]
    db.update_job(job_id, status="running", stage="resolve", message=None, error=None)

    def progress(stage: str, message: str) -> None:  # called from the pipeline thread
        db.update_job(job_id, stage=stage, message=message or None)

    try:
        # The pipeline is blocking (ffmpeg, Whisper, PyTorch); run it off the event loop so the
        # worker keeps answering arq's health checks.
        result = await asyncio.to_thread(run_ingest, source, ctx["settings"], db, progress)
    except Exception as e:
        db.update_job(job_id, status="failed", error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
        raise
    db.update_job(job_id, status="done", video_id=result.meta.video_id)
    return result.meta.video_id


async def startup(ctx: dict) -> None:
    ctx["settings"] = get_settings()
    ctx["db"] = DB(ctx["settings"].db_path)


class WorkerSettings:
    functions: ClassVar = [ingest_video]
    on_startup = startup
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_jobs = 1
    job_timeout = JOB_TIMEOUT_S
    max_tries = 1  # a failed ingest is reported to the user, who can resubmit; stages are cached


# ------------------------------------------------------------ API-side queue
class JobQueue(Protocol):
    async def enqueue(self, job_id: str, source: str) -> None: ...


class QueueUnavailable(RuntimeError):
    """Redis is not reachable at settings.redis_url."""


class ArqQueue:
    def __init__(self, redis_url: str):
        self._settings = RedisSettings.from_dsn(redis_url)
        self._settings.conn_retries = 0
        self._pool: ArqRedis | None = None

    async def enqueue(self, job_id: str, source: str) -> None:
        try:
            if self._pool is None:
                self._pool = await create_pool(self._settings)
            # _job_id = our id: arq refuses a second enqueue of the same id
            await self._pool.enqueue_job("ingest_video", job_id, source, _job_id=job_id)
        except (OSError, RedisError) as e:
            self._pool = None
            raise QueueUnavailable(
                f"Cannot reach Redis at {self._settings.host}:{self._settings.port} ({e}). "
                "Start it with: docker compose up -d redis"
            ) from e

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.aclose()
