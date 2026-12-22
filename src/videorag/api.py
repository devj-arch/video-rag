"""HTTP API (step 5): the same retrieval + answering the CLI does, served to a UI.

Run: uv run videorag serve   (docs at http://localhost:8000/docs)

Design notes:
- Models (embedder, BM25, reranker) load once per process and are reused for every request.
- Endpoints are plain `def`, so FastAPI runs them in a thread pool and a slow LLM call doesn't
  block the event loop. Retrieval runs under a lock, because the PyTorch models on MPS are not
  safe to call from several threads at once; the LLM call happens outside the lock (Ollama
  queues requests itself).
- Ingest runs in a separate worker process (see worker.py). After a job finishes, the next
  search notices the catalog changed and rebuilds the in-memory BM25 index.
"""

import asyncio
import re
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from videorag.answer import Source, generate_answer, to_sources
from videorag.config import Settings, get_settings
from videorag.db import DB, JobRow
from videorag.index import QdrantUnavailable, get_client
from videorag.ingest import expand_source, is_url
from videorag.providers.llm import LLM, LLMUnavailable, get_llm
from videorag.worker import ArqQueue, JobQueue, QueueUnavailable

Mode = Literal["dense", "bm25", "hybrid", "rerank"]


# ------------------------------------------------------------------ schemas
class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(5, ge=1, le=20)
    video_id: str | None = None
    mode: Mode | None = None


class SourceOut(BaseModel):
    sid: str
    video_id: str
    title: str
    start_s: float
    end_s: float
    url: str
    text: str
    score: float
    cited: bool = False


class LLMUsage(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class Timings(BaseModel):
    retrieval_ms: float
    llm_ms: float
    total_ms: float


class AskResponse(BaseModel):
    question: str
    answer: str  # contains [S#] markers; map them to `sources` by sid
    refused: bool
    cited: list[str]  # sids in order of first citation
    unknown_ids: list[str]  # cited ids the model was never given
    sources: list[SourceOut]
    mode: str
    timings: Timings
    llm: LLMUsage | None  # None when we refused without calling the model


class SearchResponse(BaseModel):
    question: str
    mode: str
    hits: list[SourceOut]
    retrieval_ms: float


class VideoOut(BaseModel):
    video_id: str
    title: str
    kind: str
    source: str
    duration_s: float | None
    n_chunks: int
    indexed_at: float


class IngestRequest(BaseModel):
    source: str = Field(min_length=1, max_length=2000, description="YouTube video or playlist URL")


class JobOut(BaseModel):
    id: str
    source: str
    status: str
    stage: str | None
    message: str | None
    video_id: str | None
    error: str | None
    created_at: float
    updated_at: float


def _job_out(j: JobRow) -> JobOut:
    return JobOut(**j.__dict__)


# ----------------------------------------------------------------- services
class Services:
    """Long-lived objects shared by all requests. Built lazily, so /health still answers while
    Qdrant or Ollama is down."""

    def __init__(self, settings: Settings, db: DB, retriever=None, llm: LLM | None = None):
        self.settings = settings
        self.db = db
        self._retriever = retriever
        self._llm = llm
        self._lock = threading.Lock()
        self._index_version = db.index_version()

    def _get_retriever(self):
        if self._retriever is None:
            from videorag.retrieval import Retriever

            self._retriever = Retriever(self.settings)
        return self._retriever

    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = get_llm(self.settings)
        return self._llm

    def search(self, req: SearchRequest):
        with self._lock:
            retriever = self._get_retriever()
            version = self.db.index_version()
            if version != self._index_version:  # a worker indexed something new
                retriever.refresh()
                self._index_version = version
            hits = retriever.search(req.question, req.k, mode=req.mode, video_id=req.video_id)
            return hits, retriever.refuse_below(req.mode)

    def warmup(self) -> None:
        """Load every model now rather than on the first user's request (~10 s)."""
        self.search(SearchRequest(question="warmup", k=1))


def _sources_out(sources: list[Source], cited: set[str] = frozenset()) -> list[SourceOut]:
    return [
        SourceOut(
            sid=s.sid, video_id=s.video_id, title=s.title, start_s=s.start_s, end_s=s.end_s,
            url=s.url, text=s.text, score=s.score, cited=s.sid in cited,
        )
        for s in sources
    ]


# ---------------------------------------------------------------------- app
def create_app(
    settings: Settings | None = None,
    db: DB | None = None,
    retriever=None,
    llm: LLM | None = None,
    queue: JobQueue | None = None,
    warmup: bool = False,
) -> FastAPI:
    settings = settings or get_settings()
    svc = Services(settings, db or DB(settings.db_path), retriever, llm)
    queue = queue or ArqQueue(settings.redis_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if warmup:
            try:
                svc.warmup()
            except QdrantUnavailable as e:  # keep serving /health so the problem is visible
                print(f"warmup skipped: {e}")
        yield
        if close := getattr(queue, "close", None):
            await close()

    app = FastAPI(title="Ask Your Videos", version="0.1.0", lifespan=lifespan)
    app.state.svc = svc
    app.add_middleware(  # the Vite dev server (step 8) runs on another port
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(QdrantUnavailable)
    @app.exception_handler(LLMUnavailable)
    @app.exception_handler(QueueUnavailable)
    async def _unavailable(request: Request, exc: Exception):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    def _check_video(video_id: str | None) -> None:
        if video_id is not None and svc.db.get_video(video_id) is None:
            raise HTTPException(404, f"Unknown video_id {video_id!r}")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")  # no UI yet (step 8); send browsers to the API docs

    @app.get("/health")
    def health() -> dict:
        out: dict = {"status": "ok"}
        try:
            get_client(settings)
            out["qdrant"] = "ok"
        except QdrantUnavailable:
            out["qdrant"] = "down"
        try:
            httpx.get(f"{settings.ollama_url}/api/tags", timeout=2).raise_for_status()
            out["ollama"] = "ok"
        except httpx.HTTPError:
            out["ollama"] = "down"
        try:
            import redis

            redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1).ping()
            out["redis"] = "ok"
        except redis.RedisError:
            out["redis"] = "down"
        if "down" in out.values():
            out["status"] = "degraded"
        return out

    @app.get("/videos")
    def videos() -> list[VideoOut]:
        return [VideoOut(**v.__dict__) for v in svc.db.list_videos()]

    @app.post("/search")
    def search(req: SearchRequest) -> SearchResponse:
        _check_video(req.video_id)
        t0 = time.perf_counter()
        hits, _ = svc.search(req)
        ms = (time.perf_counter() - t0) * 1000
        return SearchResponse(
            question=req.question, mode=req.mode or settings.retrieval_mode,
            hits=_sources_out(to_sources(hits)), retrieval_ms=round(ms, 1),
        )

    @app.post("/ask")
    def ask(req: SearchRequest) -> AskResponse:
        _check_video(req.video_id)
        t0 = time.perf_counter()
        hits, refuse_below = svc.search(req)
        t1 = time.perf_counter()
        ans = generate_answer(req.question, hits, svc.llm, refuse_below)
        t2 = time.perf_counter()
        return AskResponse(
            question=req.question,
            answer=ans.text,
            refused=ans.refused,
            cited=[s.sid for s in ans.cited],
            unknown_ids=ans.unknown_ids,
            sources=_sources_out(ans.sources, {s.sid for s in ans.cited}),
            mode=req.mode or settings.retrieval_mode,
            timings=Timings(
                retrieval_ms=round((t1 - t0) * 1000, 1),
                llm_ms=round((t2 - t1) * 1000, 1),
                total_ms=round((t2 - t0) * 1000, 1),
            ),
            llm=LLMUsage(
                model=ans.llm.model,
                prompt_tokens=ans.llm.prompt_tokens,
                completion_tokens=ans.llm.completion_tokens,
                latency_ms=round(ans.llm.latency_s * 1000, 1),
            )
            if ans.llm
            else None,
        )

    # ------------------------------------------------------------------ jobs
    async def _submit(source: str) -> JobRow:
        if active := svc.db.active_job_for(source):
            return active  # already queued/running: don't ingest twice
        job = svc.db.create_job(source)
        try:
            await queue.enqueue(job.id, source)
        except QueueUnavailable as e:
            svc.db.update_job(job.id, status="failed", error=str(e))
            raise
        return job

    @app.post("/jobs/ingest", status_code=202)
    async def ingest(req: IngestRequest) -> list[JobOut]:
        """Queue a YouTube video, or every video of a playlist. Local files go through
        /jobs/upload: the API never reads arbitrary paths on the server."""
        if not is_url(req.source):
            raise HTTPException(400, "source must be an http(s) URL; upload files to /jobs/upload")
        try:
            sources = await asyncio.to_thread(expand_source, req.source)
        except Exception as e:  # yt-dlp: private/removed playlist, bad URL, network
            raise HTTPException(400, f"Could not read {req.source!r}: {e}") from e
        return [_job_out(await _submit(src)) for src in sources]

    @app.post("/jobs/upload", status_code=202)
    async def upload(file: UploadFile) -> list[JobOut]:
        """Upload a video/audio file and queue it. The video id comes from the file's content,
        so uploading the same file twice reuses the cached transcript."""
        # keep only a safe basename: no separators, no leading dots (so never "." or "..")
        name = re.sub(r"[^\w.\- ]", "_", file.filename or "")[-120:].lstrip(". ") or "upload"
        dest = settings.data_dir / "uploads" / uuid.uuid4().hex[:8] / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as out:
            await asyncio.to_thread(shutil.copyfileobj, file.file, out)
        return [_job_out(await _submit(str(dest.resolve())))]

    @app.get("/jobs")
    def jobs(limit: int = 50) -> list[JobOut]:
        return [_job_out(j) for j in svc.db.list_jobs(min(max(limit, 1), 500))]

    @app.get("/jobs/{job_id}")
    def job(job_id: str) -> JobOut:
        if (j := svc.db.get_job(job_id)) is None:
            raise HTTPException(404, f"Unknown job {job_id!r}")
        return _job_out(j)

    return app
