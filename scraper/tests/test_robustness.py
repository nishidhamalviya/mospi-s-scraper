import httpx

from common.config import Settings
from scraper.crawl import crawl, discover
from scraper.db import Database
from scraper.http import PoliteClient
from scraper.normalize import clean_text, now_iso, parse_date


def test_non_string_dates_do_not_crash():
    assert parse_date(2024) is None and clean_text(2024) == "2024" and parse_date(None) is None
    assert parse_date(" 5th March, 2025 ") == "2025-03-05"
    assert now_iso().endswith("Z") and "+" not in now_iso()


def _settings(tmp_path):
    return Settings(
        _env_file=None, data_dir=tmp_path, request_delay_seconds=0, backoff_base_seconds=0, max_retries=0
    )


def test_api_discovery_with_numeric_year_and_crawl_survives(tmp_path):
    def handler(request):
        if request.url.path.endswith("get-web-publications-report-list"):
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": [
                        {
                            "title": "<b>CPI</b> Report",
                            "published_year": 2025,
                            "file_one": {"path": "/uploads/cpi.pdf"},
                            "file_two": None,
                        },
                    ],
                },
            )
        return httpx.Response(404)

    s = _settings(tmp_path)
    s.ensure_dirs()
    from collections import Counter

    with PoliteClient(s, transport=httpx.MockTransport(handler)) as client, Database(s.database_path) as db:
        stats = Counter()
        items = discover(s, client, [], max_pages=2, max_items=10, stats=stats)
        assert [(i.title, i.date_raw, i.is_file) for i in items] == [("CPI Report", "2025", True)]
        result = crawl(s, [], max_pages=1, max_items=10, client=client, db=db)
        assert result.get("new") == 1 and not result.get("errors")
