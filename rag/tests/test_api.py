import json

import pytest
from fastapi.testclient import TestClient

from common.config import Settings
from rag import api
from rag.prompt import NOT_FOUND
from rag.retriever import IndexNotBuilt, RetrievedChunk
from rag.service import RagService


class FakeRetriever:
    loaded, size = True, 2

    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, q, k=None, **_):
        return self.chunks[: (k or 5)]

    def reload(self):
        return 2


class FakeLLM:
    def __init__(self, text="CPI inflation was 0.71 percent."):
        self.text = text
        self.last_temp = None

    def chat(self, messages, temperature):
        self.last_temp = temperature
        return self.text

    def stream(self, messages, temperature):
        yield from self.text.split(" ")

    def healthy(self):
        return True


def chunk(i=1, doc="d1"):
    return RetrievedChunk(
        f"c{i}",
        doc,
        "CPI Nov 2025",
        "https://x.org/cpi",
        "2025-12-12",
        "press_release",
        "pdf",
        1,
        "CPI inflation was 0.71 percent",
        0.9,
    )


def client(chunks, llm):
    svc = RagService(Settings(_env_file=None), FakeRetriever(chunks), llm)
    api.app.dependency_overrides[api.get_service] = lambda: svc
    return TestClient(api.app), svc


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    api.app.dependency_overrides.clear()


def test_health():
    c, _ = client([chunk()], FakeLLM())
    body = c.get("/health").json()
    assert body["status"] == "ok" and body["llm_ready"] is True


def test_ask_returns_answer_and_citations_and_passes_temperature():
    llm = FakeLLM()
    c, _ = client([chunk(1), chunk(2)], llm)
    r = c.post("/ask", json={"question": "What was CPI inflation?", "k": 2, "temperature": 0.7})
    assert r.status_code == 200
    body = r.json()
    assert "0.71" in body["answer"]
    assert body["citations"][0]["url"] == "https://x.org/cpi" and len(body["citations"]) == 1
    assert llm.last_temp == 0.7


def test_ask_without_context_returns_not_found_without_calling_llm():
    llm = FakeLLM()
    c, _ = client([], llm)
    body = c.post("/ask", json={"question": "Who won the cricket match?"}).json()
    assert body == {"answer": NOT_FOUND, "citations": []} and llm.last_temp is None


def test_llm_saying_not_found_clears_citations():
    c, _ = client([chunk()], FakeLLM(NOT_FOUND))
    assert c.post("/ask", json={"question": "Something unrelated?"}).json()["citations"] == []


def test_validation_errors():
    c, _ = client([chunk()], FakeLLM())
    assert c.post("/ask", json={"question": "hi"}).status_code == 422
    assert c.post("/ask", json={"question": "valid question", "k": 99}).status_code == 422


def test_stream_event_order():
    c, _ = client([chunk()], FakeLLM("a b c"))
    r = c.post("/ask/stream", json={"question": "stream please"})
    events = [json.loads(line) for line in r.text.splitlines()]
    assert [e["type"] for e in events] == ["citations", "token", "token", "token", "done"]
    assert events[-1]["not_found"] is False


def test_index_missing_gives_503():
    class Broken(FakeRetriever):
        def retrieve(self, *a, **k):
            raise IndexNotBuilt("no index")

    svc = RagService(Settings(_env_file=None), Broken([]), FakeLLM())
    api.app.dependency_overrides[api.get_service] = lambda: svc
    assert TestClient(api.app).post("/ask", json={"question": "anything here"}).status_code == 503
