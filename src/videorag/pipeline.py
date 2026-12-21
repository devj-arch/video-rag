"""The full ingest pipeline as one function, shared by the CLI and the background worker.

Each stage is cached on disk (see ingest.py / chunking.py / index.py), so re-running a job that
crashed halfway resumes from the first unfinished stage.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from videorag import ingest as ing
from videorag.chunking import stage_chunk
from videorag.config import Settings
from videorag.db import DB
from videorag.index import stage_index
from videorag.models import VideoMeta, fmt_ts

STAGES = ("resolve", "audio", "transcribe", "chunk", "index")

# on_stage(stage, message) is called when a stage starts (message "") and when it finishes.
ProgressFn = Callable[[str, str], None]


@dataclass(frozen=True)
class IngestResult:
    meta: VideoMeta
    n_chunks: int
    n_points: int
    indexed_now: bool  # False when Qdrant already held exactly these chunks


def _noop(stage: str, message: str) -> None:
    pass


def run_ingest(
    source: str, settings: Settings, db: DB | None = None, on_stage: ProgressFn = _noop
) -> IngestResult:
    on_stage("resolve", "")
    meta = ing.resolve(source, settings)
    dur = f" ({fmt_ts(meta.duration_s)})" if meta.duration_s else ""
    on_stage("resolve", f"{meta.video_id}  {meta.title!r}{dur}")

    on_stage("audio", "")
    t0 = time.perf_counter()
    wav = ing.stage_audio(meta, settings)
    on_stage("audio", f"{wav}  ({time.perf_counter() - t0:.1f}s)")

    on_stage("transcribe", "")
    t0 = time.perf_counter()
    tpath = ing.stage_transcribe(meta, wav, settings)
    elapsed = time.perf_counter() - t0
    transcript = ing.load_transcript(tpath)
    rtf = f", {meta.duration_s / elapsed:.0f}x realtime" if meta.duration_s and elapsed > 1 else ""
    on_stage(
        "transcribe",
        f"{tpath}  ({len(transcript.segments)} segments, lang={transcript.language}, "
        f"{elapsed:.1f}s{rtf})",
    )

    on_stage("chunk", "")
    cpath = stage_chunk(meta, transcript, settings)
    n_chunks = len(json.loads(cpath.read_text()))
    on_stage("chunk", f"{cpath}  ({n_chunks} chunks)")

    on_stage("index", "")
    t0 = time.perf_counter()
    n_pts, did = stage_index(meta, cpath, settings)
    note = f"{time.perf_counter() - t0:.1f}s" if did else "already indexed"
    on_stage("index", f"{settings.qdrant_collection}  ({n_pts} points, {note})")

    if db is not None:
        db.upsert_video(meta, n_chunks)
    return IngestResult(meta=meta, n_chunks=n_chunks, n_points=n_pts, indexed_now=did)
