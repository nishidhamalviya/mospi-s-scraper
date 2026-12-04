"""API behaviour that matters in production: status codes, health, streaming errors, ingest."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from common.config import Settings
from rag import api
from rag.llm import LLMError
from rag.retriever import IndexNotBuilt, Retriever
from rag.service import RagService
from rag.tests.test_api import FakeLLM, FakeRetriever, chunk


class RaisingLLM(FakeLLM):
    def __init__(self, err):
        super().__init__()
        self.err = err

    def chat(self, messages, temperature):
        raise self.err

    def stream(self, messages, temperature):
        raise self.err
        yield  # pragma: no cover


def make_client(svc):
    api.app.dependency_overrides[api.get_service] = lambda: svc
    return TestClient(api.app)


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    api.app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "err,status",
    [
        (LLMError("slow down", "rate_limited", 429, 12), 429),
        (LLMError("no key", "not_configured"), 503),
        (LLMError("timeout", "timeout"), 504),
        (LLMError("bad key", "auth", 401), 502),
    ],
)
def test_llm_errors_map_to_honest_status_codes(err, status):
    c = make_client(RagService(Settings(_env_file=None), FakeRetriever([chunk()]), RaisingLLM(err)))
    r = c.post("/ask", json={"question": "What was CPI?"})
    assert r.status_code == status and r.json()["detail"]
    if status == 429:
        assert r.headers["retry-after"] == "12"


def test_stream_missing_index_is_503_and_llm_failure_is_error_event():
    class Broken(FakeRetriever):
        def retrieve(self, *a, **k):
            raise IndexNotBuilt("no index")

    c = make_client(RagService(Settings(_env_file=None), Broken([]), FakeLLM()))
    assert c.post("/ask/stream", json={"question": "anything here"}).status_code == 503

    c = make_client(
        RagService(Settings(_env_file=None), FakeRetriever([chunk()]), RaisingLLM(LLMError("upstream down")))
    )
    r = c.post("/ask/stream", json={"question": "anything here"})
    events = [json.loads(line) for line in r.text.splitlines()]
    assert r.status_code == 200 and [e["type"] for e in events] == ["citations", "error"]
    assert "upstream down" in events[-1]["detail"]


def test_health_is_200_and_degraded_without_index(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path)
    r = Retriever(s)
    with pytest.raises(IndexNotBuilt):
        r.load()
    c = make_client(RagService(s, r, FakeLLM()))
    body = c.get("/health").json()
    assert body["status"] == "degraded" and body["index_loaded"] is False and body["index_error"]
    assert c.post("/ask", json={"question": "What is CPI?"}).status_code == 503
    assert c.get("/").status_code == 200


def test_citations_include_pages():
    c = make_client(RagService(Settings(_env_file=None), FakeRetriever([chunk(1), chunk(2)]), FakeLLM()))
    body = c.post("/ask", json={"question": "What was CPI inflation?"}).json()
    assert body["citations"][0]["pages"] == [1]


def _tiny_data(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path, ingest_token="s3cret")
    s.ensure_dirs()
    pd.DataFrame(
        {
            "chunk_id": ["a", "b"],
            "doc_id": ["d1", "d2"],
            "file_id": "",
            "source_type": "pdf",
            "chunk_index": 0,
            "page": [1, 2],
            "text": ["consumer price index inflation", "labour force unemployment"],
            "n_tokens": 4,
            "title": ["CPI", "PLFS"],
            "url": ["https://x/1", "https://x/2"],
            "date_published": "2025-01-01",
            "category": "press_release",
            "subject": "general",
        }
    ).to_parquet(s.processed_dir / "chunks.parquet", index=False)
    return s


def test_ingest_requires_token_and_rebuilds_in_child_process(tmp_path):
    s = _tiny_data(tmp_path)
    svc = RagService(s, Retriever(s), FakeLLM())
    c = make_client(svc)
    assert c.post("/ingest", json={}).status_code == 401
    assert c.post("/ingest", json={}, headers={"X-Ingest-Token": "wrong"}).status_code == 401
    r = c.post("/ingest", json={}, headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "rebuilt" and r.json()["chunks"] == 2
    assert svc.retriever.retrieve("unemployment", k=1)[0].title == "PLFS"


def test_ingest_full_without_database_and_busy(tmp_path):
    s = _tiny_data(tmp_path)
    c = make_client(RagService(s, Retriever(s), FakeLLM()))
    h = {"X-Ingest-Token": "s3cret"}
    r = c.post("/ingest", json={"full": True}, headers=h)
    assert r.status_code == 409 and "database" in r.json()["detail"]
    api._ingest_lock.acquire()
    try:
        assert c.post("/ingest", json={}, headers=h).status_code == 409
    finally:
        api._ingest_lock.release()


def test_ingest_returns_501_on_vercel(tmp_path, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    s = _tiny_data(tmp_path)
    c = make_client(RagService(s, Retriever(s), FakeLLM()))
    r = c.post("/ingest", json={}, headers={"X-Ingest-Token": "s3cret"})
    assert r.status_code == 501 and "serverless" in r.json()["detail"]
    assert c.get("/health").json()["ingest_enabled"] is False
