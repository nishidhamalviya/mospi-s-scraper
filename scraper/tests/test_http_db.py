import httpx
import pytest

from common.config import Settings
from scraper.db import Database
from scraper.http import FetchError, PoliteClient
from scraper.models import Document


def settings(**kw):
    return Settings(_env_file=None, request_delay_seconds=0, backoff_base_seconds=0, max_retries=2, **kw)


def client_for(handler, **kw):
    return PoliteClient(settings(**kw), transport=httpx.MockTransport(handler))


def test_retries_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, text="ok")

    with client_for(handler) as c:
        assert c.get("https://a.test/x").text() == "ok"
    assert calls["n"] == 3


def test_gives_up_with_context():
    with client_for(lambda r: httpx.Response(404 if r.url.path == "/robots.txt" else 500)) as c:
        with pytest.raises(FetchError) as e:
            c.get("https://a.test/x")
    assert e.value.status == 500 and "a.test/x" in str(e.value)


def test_4xx_not_retried():
    seen = []

    def handler(req):
        seen.append(req.url.path)
        return httpx.Response(404)

    with client_for(handler) as c, pytest.raises(FetchError):
        c.get("https://a.test/missing")
    assert seen.count("/missing") == 1


def test_robots_disallow_is_respected():
    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private/")
        return httpx.Response(200, text="hi")

    with client_for(handler) as c:
        assert c.get("https://a.test/public").text() == "hi"
        with pytest.raises(FetchError, match="robots"):
            c.get("https://a.test/private/x")


def test_conditional_get_304():
    def handler(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        return (
            httpx.Response(304)
            if req.headers.get("if-none-match") == "abc"
            else httpx.Response(200, text="x")
        )

    with client_for(handler) as c:
        assert c.get("https://a.test/p", etag="abc").not_modified


def test_size_cap():
    def handler(req):
        return (
            httpx.Response(404) if req.url.path == "/robots.txt" else httpx.Response(200, content=b"x" * 5000)
        )

    with client_for(handler) as c, pytest.raises(FetchError, match="exceeds"):
        c.get("https://a.test/big", max_bytes=1000)


def _doc(**kw):
    base = dict(
        id="d1",
        title="T",
        url="https://a.test/1",
        date_published="2025-01-01",
        summary="s",
        category="press_release",
        subject="general",
        hash="h1",
        body_text="b",
        file_links=["https://a.test/a.pdf"],
    )
    base.update(kw)
    return Document(**base)


def test_db_upsert_idempotent_and_detects_change(tmp_path):
    with Database(tmp_path / "t.db") as db:
        assert db.upsert_document(_doc()) == "new"
        assert db.upsert_document(_doc()) == "unchanged"
        assert db.upsert_document(_doc(hash="h2", title="T2")) == "updated"
        assert db.query("SELECT COUNT(*) FROM documents")[0][0] == 1
        files = db.query("SELECT file_type, status FROM files")
        assert [(r[0], r[1]) for r in files] == [("pdf", "pending")]
