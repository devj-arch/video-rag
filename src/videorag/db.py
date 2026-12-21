"""SQLite metadata: the video catalog and ingest jobs.

Qdrant holds the chunks and vectors; this file holds the small relational facts around them
(which videos exist, what each ingest job is doing). The API process and the worker process
both open the same file, so every call uses a short-lived connection and WAL mode, which lets
readers keep reading while the worker writes.
"""

import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from videorag.models import VideoMeta

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id   TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    kind       TEXT NOT NULL,
    source     TEXT NOT NULL,
    duration_s REAL,
    n_chunks   INTEGER NOT NULL,
    indexed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id         TEXT PRIMARY KEY,
    source     TEXT NOT NULL,
    status     TEXT NOT NULL,      -- queued | running | done | failed
    stage      TEXT,               -- resolve | audio | transcribe | chunk | index
    message    TEXT,
    video_id   TEXT,
    error      TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""

JOB_STATUSES = ("queued", "running", "done", "failed")


@dataclass(frozen=True)
class VideoRow:
    video_id: str
    title: str
    kind: str
    source: str
    duration_s: float | None
    n_chunks: int
    indexed_at: float


@dataclass(frozen=True)
class JobRow:
    id: str
    source: str
    status: str
    stage: str | None
    message: str | None
    video_id: str | None
    error: str | None
    created_at: float
    updated_at: float


class DB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:  # commits on success, rolls back on exception
                yield conn
        finally:
            conn.close()

    # ---------------------------------------------------------------- videos
    def upsert_video(self, meta: VideoMeta, n_chunks: int) -> None:
        with self._conn() as c:
            c.execute(
                """INSERT INTO videos VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(video_id) DO UPDATE SET title=excluded.title,
                     kind=excluded.kind, source=excluded.source, duration_s=excluded.duration_s,
                     n_chunks=excluded.n_chunks, indexed_at=excluded.indexed_at""",
                (meta.video_id, meta.title, meta.kind, meta.source, meta.duration_s, n_chunks,
                 time.time()),
            )

    def list_videos(self) -> list[VideoRow]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM videos ORDER BY indexed_at DESC").fetchall()
        return [VideoRow(**dict(r)) for r in rows]

    def get_video(self, video_id: str) -> VideoRow | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        return VideoRow(**dict(r)) if r else None

    def index_version(self) -> tuple[int, float]:
        """Changes whenever a video is (re)indexed; the API uses it to know when to rebuild its
        in-memory BM25 index."""
        with self._conn() as c:
            n, latest = c.execute("SELECT COUNT(*), MAX(indexed_at) FROM videos").fetchone()
        return n, latest or 0.0

    # ------------------------------------------------------------------ jobs
    def create_job(self, source: str) -> JobRow:
        now = time.time()
        job_id = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute(
                "INSERT INTO jobs (id, source, status, created_at, updated_at) "
                "VALUES (?, ?, 'queued', ?, ?)",
                (job_id, source, now, now),
            )
        return self.get_job(job_id)

    def update_job(self, job_id: str, **fields) -> None:
        allowed = {"status", "stage", "message", "video_id", "error"}
        if bad := set(fields) - allowed:
            raise ValueError(f"unknown job fields {bad}")
        if "status" in fields and fields["status"] not in JOB_STATUSES:
            raise ValueError(f"bad status {fields['status']!r}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as c:
            c.execute(
                f"UPDATE jobs SET {cols}, updated_at = ? WHERE id = ?",
                (*fields.values(), time.time(), job_id),
            )

    def get_job(self, job_id: str) -> JobRow | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return JobRow(**dict(r)) if r else None

    def active_job_for(self, source: str) -> JobRow | None:
        """A queued or running job for this source, so double-submits don't ingest twice."""
        with self._conn() as c:
            r = c.execute(
                "SELECT * FROM jobs WHERE source = ? AND status IN ('queued', 'running') "
                "ORDER BY created_at DESC LIMIT 1",
                (source,),
            ).fetchone()
        return JobRow(**dict(r)) if r else None

    def list_jobs(self, limit: int = 50) -> list[JobRow]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [JobRow(**dict(r)) for r in rows]
