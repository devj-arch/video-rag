import pytest

from videorag.db import DB
from videorag.models import VideoMeta


@pytest.fixture
def db(tmp_path):
    return DB(tmp_path / "t.db")


def meta(vid="v1", title="T"):
    return VideoMeta(video_id=vid, title=title, source="/x.mp4", kind="local", duration_s=60.0)


def test_upsert_video_inserts_then_updates(db):
    db.upsert_video(meta(title="old"), 3)
    db.upsert_video(meta(title="new"), 5)
    (v,) = db.list_videos()
    assert (v.title, v.n_chunks) == ("new", 5)
    assert db.get_video("v1") == v
    assert db.get_video("nope") is None


def test_index_version_changes_on_ingest(db):
    before = db.index_version()
    assert before == (0, 0.0)
    db.upsert_video(meta(), 3)
    after = db.index_version()
    assert after != before and after[0] == 1


def test_job_lifecycle(db):
    job = db.create_job("https://youtu.be/x")
    assert job.status == "queued" and job.stage is None
    db.update_job(job.id, status="running", stage="audio")
    db.update_job(job.id, status="done", video_id="v1", message="ok")
    got = db.get_job(job.id)
    assert (got.status, got.stage, got.video_id) == ("done", "audio", "v1")
    assert got.updated_at >= got.created_at
    assert [j.id for j in db.list_jobs()] == [job.id]


def test_update_job_rejects_unknown_fields_and_statuses(db):
    job = db.create_job("s")
    with pytest.raises(ValueError):
        db.update_job(job.id, id="hijack")
    with pytest.raises(ValueError):
        db.update_job(job.id, status="exploded")


def test_two_handles_share_state(tmp_path):
    a, b = DB(tmp_path / "t.db"), DB(tmp_path / "t.db")  # API process + worker process
    job = a.create_job("s")
    b.update_job(job.id, status="running")
    assert a.get_job(job.id).status == "running"
