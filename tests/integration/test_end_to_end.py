"""Crawl -> parse -> ETL -> index -> retrieve, against a mocked site (no network, no LLM)."""

import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from common.config import Settings
from pipeline.run import run as run_etl
from rag.retriever import Retriever
from scraper.crawl import crawl
from scraper.db import Database
from scraper.http import PoliteClient
from scraper.parse import parse_pending
from scraper.report import build_report

FIX = Path(__file__).resolve().parents[2] / "scraper" / "tests" / "fixtures"
SITE = "https://www.mospi.gov.in"


def mock_site(request: httpx.Request) -> httpx.Response:
    path, query = request.url.path, request.url.query.decode()
    routes = {
        ("/publications-reports", ""): "listing_page1.html",
        ("/publications-reports", "page=2"): "listing_page2.html",
        ("/publications-reports/innerpage/101", ""): "detail_101.html",
        ("/publications-reports/innerpage/102", ""): "detail_102.html",
        ("/publications-reports/innerpage/103", ""): "detail_103.html",
    }
    if (path, query) in routes:
        return httpx.Response(
            200,
            text=(FIX / routes[(path, query)]).read_text(),
            headers={"content-type": "text/html; charset=utf-8", "etag": f'"{path}"'},
        )
    if path in ("/uploads/publications_reports/cpi_nov2025.pdf", "/files/flash_nov.pdf"):
        return httpx.Response(200, content=(FIX / "sample.pdf").read_bytes())
    return httpx.Response(404)  # includes /robots.txt


@pytest.fixture()
def env(tmp_path):
    s = Settings(
        _env_file=None,
        data_dir=tmp_path,
        embedding_backend="hash",
        request_delay_seconds=0,
        backoff_base_seconds=0,
        concurrency=3,
        top_k=3,
    )
    s.ensure_dirs()
    return s


def test_full_pipeline(env):
    seed = f"{SITE}/publications-reports"
    with (
        PoliteClient(env, transport=httpx.MockTransport(mock_site)) as client,
        Database(env.database_path) as db,
    ):
        # ---- crawl (+ idempotency)
        first = crawl(env, [seed], max_pages=5, max_items=50, client=client, db=db)
        assert first["new"] == 4 and first.get("errors", 0) == 0  # 101,102,103 + flash_nov.pdf
        assert first["listing_pages"] == 2
        second = crawl(env, [seed], max_pages=5, max_items=50, client=client, db=db)
        assert second.get("new", 0) == 0 and second["unchanged"] == 4
        assert db.query("SELECT COUNT(*) FROM documents")[0][0] == 4

        # ---- parse PDFs: text + table, tolerate re-runs
        stats = parse_pending(env, client, db, max_files=10)
        assert stats == {"parsed": 2}
        assert db.query("SELECT COUNT(*) FROM tables")[0][0] >= 1
        assert parse_pending(env, client, db, max_files=10) == {}
        again = parse_pending(env, client, db, max_files=10, refresh=True)
        assert again == {"unchanged": 2}
        report = build_report(db)
        assert report["documents"] == 4 and report["files_by_status"] == {"done": 2}

    # ---- ETL
    result = run_etl(env, index=True)
    assert result["documents"] == 4 and result["chunks"] >= 4
    out = env.processed_dir
    for name in (
        "documents.parquet",
        "files.parquet",
        "tables.parquet",
        "chunks.parquet",
        "validation_report.json",
        "datasets/catalog.json",
        "index/meta.json",
    ):
        assert (out / name).exists(), name
    meta = json.loads((out / "index" / "meta.json").read_text())
    assert meta["format"] == 2 and meta["n_chunks"] == result["chunks"]
    for name in ("postings.npz", "vocab.txt", "docmap.npy", "chunks.sqlite"):
        assert (out / "index" / meta["dir"] / name).exists(), name
    catalog = json.loads((out / "datasets" / "catalog.json").read_text())
    assert catalog["counts"]["documents"] == 4
    assert catalog["documents_by_month"]["2025-11"] >= 1
    assert any(m["path"].endswith("chunks.parquet") for m in catalog["manifest"])
    chunks = pd.read_parquet(out / "chunks.parquet")
    assert {"pdf", "table", "page"} <= set(chunks["source_type"])
    assert chunks["doc_id"].isin(pd.read_parquet(out / "documents.parquet")["id"]).all()  # lineage

    # ---- retrieval finds the right source with provenance
    hits = Retriever(env).retrieve("year-on-year inflation all India CPI November 2025", k=3)
    assert hits and hits[0].url.startswith(SITE)
    assert any("0.71" in h.text for h in hits)
