"""Job endpoints and the worker function, with a fake queue and a fake pipeline."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from videorag import api as api_mod
from videorag import worker as worker_mod
from videorag.api import create_app
from videorag.config import Settings
from videorag.db import DB
from videorag.worker import QueueUnavailable


class FakeQueue:
    def __init__(self, down=False):
        self.items, self.down = [], down

    async def enqueue(self, job_id, source):
        if self.down:
            raise QueueUnavailable("Cannot reach Redis")
        self.items.append((job_id, source))


@pytest.fixture
def db(tmp_path):
    return DB(tmp_path / "t.db")


def client(db, tmp_path, queue=None):
    queue = queue or FakeQueue()
    app = create_app(Settings(data_dir=tmp_path), db=db, retriever=object(), llm=object(),
                     queue=queue)
    return TestClient(app), queue


URL = "https://www.youtube.com/watch?v=abc"


def test_ingest_url_queues_job(db, tmp_path):
    c, q = client(db, tmp_path)
    r = c.post("/jobs/ingest", json={"source": URL})
    assert r.status_code == 202
    (job,) = r.json()
    assert job["status"] == "queued" and q.items == [(job["id"], URL)]
    assert c.get(f"/jobs/{job['id']}").json()["source"] == URL


def test_resubmitting_active_source_returns_same_job(db, tmp_path):
    c, q = client(db, tmp_path)
    a = c.post("/jobs/ingest", json={"source": URL}).json()[0]
    b = c.post("/jobs/ingest", json={"source": URL}).json()[0]
    assert a["id"] == b["id"] and len(q.items) == 1


def test_finished_source_can_be_resubmitted(db, tmp_path):
    c, q = client(db, tmp_path)
    a = c.post("/jobs/ingest", json={"source": URL}).json()[0]
    db.update_job(a["id"], status="done")
    b = c.post("/jobs/ingest", json={"source": URL}).json()[0]
    assert a["id"] != b["id"] and len(q.items) == 2


def test_playlist_expands_to_one_job_per_video(db, tmp_path, monkeypatch):
    vids = [f"https://www.youtube.com/watch?v={i}" for i in "xyz"]
    monkeypatch.setattr(api_mod, "expand_source", lambda s: vids)
    c, q = client(db, tmp_path)
    jobs = c.post("/jobs/ingest", json={"source": URL + "&list=PL1"}).json()
    assert [j["source"] for j in jobs] == vids and len(q.items) == 3


@pytest.mark.parametrize("source", ["/etc/passwd", "test-vids/a.mp4", "file:///etc/passwd"])
def test_local_paths_are_rejected(db, tmp_path, source):
    c, q = client(db, tmp_path)
    assert c.post("/jobs/ingest", json={"source": source}).status_code == 400
    assert q.items == []


def test_redis_down_is_503_and_job_marked_failed(db, tmp_path):
    c, _ = client(db, tmp_path, FakeQueue(down=True))
    r = c.post("/jobs/ingest", json={"source": URL})
    assert r.status_code == 503
    (job,) = c.get("/jobs").json()
    assert job["status"] == "failed" and "Redis" in job["error"]


@pytest.mark.parametrize("filename", ["../../evil name?.mp4", "..", ".", "/etc/passwd"])
def test_upload_saves_file_inside_uploads_and_queues_it(db, tmp_path, filename):
    c, q = client(db, tmp_path)
    r = c.post("/jobs/upload", files={"file": (filename, b"\x00\x01", "video/mp4")})
    assert r.status_code == 202
    ((_, path),) = q.items
    saved = Path(path)
    assert saved.parent.parent == tmp_path.joinpath("uploads").resolve()
    assert not saved.name.startswith(".")
    assert saved.read_bytes() == b"\x00\x01"


def test_unknown_job_is_404(db, tmp_path):
    c, _ = client(db, tmp_path)
    assert c.get("/jobs/nope").status_code == 404


# ------------------------------------------------------------------ worker
def run_worker_job(db, monkeypatch, fake_ingest):
    monkeypatch.setattr(worker_mod, "run_ingest", fake_ingest)
    job = db.create_job("src")
    ctx = {"db": db, "settings": Settings()}
    try:
        asyncio.run(worker_mod.ingest_video(ctx, job.id, "src"))
    except RuntimeError:
        pass
    return db.get_job(job.id)


def test_worker_records_progress_and_success(db, monkeypatch):
    def fake(source, settings, db_, progress):
        progress("transcribe", "")
        progress("transcribe", "done in 3s")
        return SimpleNamespace(meta=SimpleNamespace(video_id="vid1"))

    job = run_worker_job(db, monkeypatch, fake)
    assert (job.status, job.stage, job.message, job.video_id) == (
        "done", "transcribe", "done in 3s", "vid1")


def test_worker_records_failure(db, monkeypatch):
    def fake(source, settings, db_, progress):
        progress("audio", "")
        raise RuntimeError("ffmpeg exploded")

    job = run_worker_job(db, monkeypatch, fake)
    assert job.status == "failed" and job.stage == "audio"
    assert job.error == "RuntimeError: ffmpeg exploded"
