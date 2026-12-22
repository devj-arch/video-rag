"""API contract tests with in-memory fakes: no Qdrant, models or Ollama needed."""

import pytest
from fastapi.testclient import TestClient
from qdrant_client import models

from videorag.answer import REFUSAL
from videorag.api import create_app
from videorag.config import Settings
from videorag.db import DB
from videorag.models import VideoMeta
from videorag.providers.llm import LLMResult, LLMUnavailable


def hit(i, score, vid="v1"):
    return models.ScoredPoint(
        id=f"00000000-0000-0000-0000-00000000000{i}", version=0, score=score,
        payload={"video_id": vid, "title": "Talk", "start_s": 60.0 * i, "end_s": 60.0 * i + 45,
                 "url": f"https://youtu.be/{vid}?t={60 * i}", "text": f"chunk {i}"},
    )


class FakeRetriever:
    def __init__(self, hits):
        self.hits, self.calls, self.refreshes = hits, [], 0

    def search(self, query, k, mode=None, video_id=None):
        self.calls.append((query, k, mode, video_id))
        return self.hits[:k]

    def refuse_below(self, mode=None):
        return 0.0003 if (mode or "rerank") == "rerank" else None

    def refresh(self):
        self.refreshes += 1


class FakeLLM:
    name = "fake"

    def __init__(self, text="Answer [S2] and [S1]. Also [S9].", fail=False):
        self.text, self.fail, self.calls = text, fail, 0

    def generate(self, system, user):
        self.calls += 1
        if self.fail:
            raise LLMUnavailable("Cannot reach Ollama")
        return LLMResult(self.text, "fake", 100, 10, 0.25)


@pytest.fixture
def db(tmp_path):
    d = DB(tmp_path / "t.db")
    d.upsert_video(VideoMeta(video_id="v1", title="Talk", source="u", kind="youtube"), 3)
    return d


def client(db, hits=None, llm=None):
    retriever = FakeRetriever(hits if hits is not None else [hit(1, 0.9), hit(2, 0.5)])
    app = create_app(Settings(), db=db, retriever=retriever, llm=llm or FakeLLM())
    return TestClient(app), retriever


def test_ask_returns_cited_answer(db):
    c, _ = client(db)
    r = c.post("/ask", json={"question": "what?"})
    assert r.status_code == 200
    body = r.json()
    assert body["cited"] == ["S2", "S1"]
    assert body["unknown_ids"] == ["S9"]
    assert body["refused"] is False
    assert [s["cited"] for s in body["sources"]] == [True, True]
    assert body["sources"][0]["url"] == "https://youtu.be/v1?t=60"
    assert body["llm"]["prompt_tokens"] == 100
    assert body["timings"]["total_ms"] >= body["timings"]["llm_ms"]


def test_ask_refuses_without_llm_when_retrieval_is_weak(db):
    llm = FakeLLM()
    c, _ = client(db, hits=[hit(1, 0.0001)], llm=llm)
    body = c.post("/ask", json={"question": "weather?"}).json()
    assert body["refused"] is True and body["answer"] == REFUSAL
    assert body["llm"] is None and llm.calls == 0


def test_ask_passes_options_to_retriever(db):
    c, retriever = client(db)
    c.post("/ask", json={"question": "q", "k": 3, "mode": "hybrid", "video_id": "v1"})
    assert retriever.calls == [("q", 3, "hybrid", "v1")]


@pytest.mark.parametrize("body", [
    {"question": ""}, {"question": "q", "k": 0}, {"question": "q", "k": 99},
    {"question": "q", "mode": "magic"}, {},
])
def test_ask_validates_input(db, body):
    c, _ = client(db)
    assert c.post("/ask", json=body).status_code == 422


def test_unknown_video_is_404(db):
    c, _ = client(db)
    assert c.post("/ask", json={"question": "q", "video_id": "nope"}).status_code == 404


def test_llm_down_is_503(db):
    c, _ = client(db, llm=FakeLLM(fail=True))
    r = c.post("/ask", json={"question": "q"})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_search_returns_hits_without_llm(db):
    llm = FakeLLM()
    c, _ = client(db, llm=llm)
    body = c.post("/search", json={"question": "q", "k": 1}).json()
    assert [h["sid"] for h in body["hits"]] == ["S1"] and llm.calls == 0


def test_videos_lists_catalog(db):
    c, _ = client(db)
    assert [v["video_id"] for v in c.get("/videos").json()] == ["v1"]


def test_bm25_refreshes_after_new_video_is_indexed(db):
    c, retriever = client(db)
    c.post("/search", json={"question": "q"})
    assert retriever.refreshes == 0
    db.upsert_video(VideoMeta(video_id="v2", title="New", source="u", kind="youtube"), 5)
    c.post("/search", json={"question": "q"})
    assert retriever.refreshes == 1


def test_root_redirects_to_docs(db):
    c, _ = client(db)
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"
