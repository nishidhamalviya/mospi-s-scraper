"""Discovery + incremental fetch of listing and detail pages.

python -m scraper.crawl --seed-url https://www.mospi.gov.in/publications-reports --max-pages 5
"""

from __future__ import annotations

import argparse
import sys
import json
from typing import List
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from common.config import Settings, get_settings
from common.logging import configure_logging, get_logger
from scraper.db import Database
from scraper.http import FetchError, PoliteClient
from scraper.models import Document, ListingItem
from scraper.normalize import (
    document_id,
    fingerprint,
    infer_subject,
    parse_date,
    sha256_bytes,
    standardize_category,
)
from scraper.parsers import is_file_url, parse_detail, parse_listing, settings_listing_args

log = get_logger("scraper.crawl")


def _with_page_param(url: str, param: str, page: int) -> str:
    p = urlparse(url)
    q = dict(parse_qsl(p.query))
    q[param] = str(page)
    return urlunparse(p._replace(query=urlencode(q)))


def discover(
    settings: Settings,
    client: PoliteClient,
    seeds: List[str],
    max_pages: int,
    max_items: int,
    stats: Counter,
) -> List[ListingItem]:
    """Discover publications through the JSON API, with HTML fallback."""

    import html
    import re
    from urllib.parse import urljoin

    api_url = "https://www.mospi.gov.in/api/publications-reports/get-web-publications-report-list"
    items: List[ListingItem] = []
    api_failed = False

    # Try the JSON API first.
    for page in range(1, max_pages + 1):
        if len(items) >= max_items:
            break

        payload = {
            "page_no": page,
            "page_size": min(max_items - len(items), 50),
            "search_term": "",
            "sort_field": "",
            "sort_order": "",
            "from_date": "",
            "to_date": "",
            "lang": "en",
            "data_source": "web",
        }

        try:
            response = client.post_json(api_url, payload)
            result = json.loads(response.text())

            if result.get("status") != "success":
                api_failed = True
                break

            records = result.get("data", [])
            if not records:
                break

            for record in records:
                title = html.unescape(
                    re.sub(r"<[^>]+>", " ", record.get("title") or "")
                ).strip()

                if not title:
                    continue

                for field in ("file_one", "file_two", "file_three"):
                    file_info = record.get(field)
                    if not isinstance(file_info, dict):
                        continue

                    path = file_info.get("path")
                    if not path:
                        continue

                    file_url = urljoin(
                        "https://www.mospi.gov.in/",
                        path.lstrip("/")
                    )

                    items.append(
                        ListingItem(
                            url=file_url,
                            title=title,
                            date_raw=record.get("published_year"),
                            is_file=True,
                        )
                    )

                    if len(items) >= max_items:
                        break

                if len(items) >= max_items:
                    break

            stats["listing_pages"] += 1

        except Exception as exc:
            log.warning(
                "api_discovery_failed_using_html_fallback",
                extra={"page": page, "error": str(exc)},
            )
            api_failed = True
            break

    if items and not api_failed:
        stats["items_found"] = len(items)
        return items[:max_items]

    # Fall back to HTML listing pages.
    log.info("starting_html_discovery_fallback")

    items = []
    seen = set()

    for seed in seeds:
        current_url = seed

        for page in range(1, max_pages + 1):
            if len(items) >= max_items:
                break

            try:
                response = client.get_html(current_url)
                listing = parse_listing(
                    response.text(),
                    response.final_url,
                    **settings_listing_args(settings),
                )

                stats["listing_pages"] += 1

                for item in listing.items:
                    if item.url not in seen:
                        seen.add(item.url)
                        items.append(item)

                    if len(items) >= max_items:
                        break

                if len(items) >= max_items:
                    break

                if listing.next_url:
                    current_url = listing.next_url
                elif page < max_pages:
                    param = settings.pagination_param or "page"
                    current_url = _with_page_param(seed, param, page + 1)
                else:
                    break

            except Exception as exc:
                log.warning(
                    "html_discovery_failed",
                    extra={"url": current_url, "error": str(exc)},
                )
                break

    stats["items_found"] = len(items)
    return items[:max_items]



def _build_document(
    url: str,
    title: str,
    date_iso: Optional[str],
    summary: str,
    category_raw: str,
    body: str,
    file_links: List[str],
) -> Document:
    return Document(
        id=document_id(url),
        title=title,
        url=url,
        date_published=date_iso,
        summary=summary,
        category=standardize_category(category_raw, url, title),
        subject=infer_subject(title, summary),
        hash=fingerprint(title, date_iso, summary, file_links, body),
        body_text=body,
        file_links=file_links,
    )


def process_item(item: ListingItem, settings: Settings, client: PoliteClient, db: Database) -> str:
    if item.is_file:  # listing points straight at a PDF/XLS: nothing to fetch yet
        doc = _build_document(item.url, item.title, parse_date(item.date_raw), "", "", "", [item.url])
        return db.upsert_document(doc)
    cached = db.get_cache(item.url)
    try:
        res = client.get_html(
            item.url,
            etag=cached["etag"] if cached else None,
            last_modified=cached["last_modified"] if cached else None,
        )
    except FetchError as exc:
        log.error("detail_fetch_failed", extra={"url": item.url, "status": exc.status, "reason": exc.reason})
        return "error"
    if res.not_modified:
        return "unchanged"
    detail = parse_detail(res.text(), res.final_url)
    title = detail.title or item.title
    if not title:
        log.error("detail_parse_failed", extra={"url": item.url, "reason": "no title found"})
        return "error"
    doc = _build_document(
        item.url,
        title,
        detail.date_published or parse_date(item.date_raw),
        detail.summary,
        detail.category_raw,
        detail.body_text,
        detail.file_links,
    )
    status = db.upsert_document(doc)
    if status != "unchanged":
        settings.raw_html_dir.mkdir(parents=True, exist_ok=True)
        (settings.raw_html_dir / f"{doc.id}.html").write_bytes(res.content)
    db.set_cache(
        item.url, res.headers.get("etag"), res.headers.get("last-modified"), sha256_bytes(res.content)
    )
    return status


def crawl(
    settings: Settings,
    seeds: Sequence[str],
    max_pages: int,
    max_items: int,
    client: PoliteClient,
    db: Database,
) -> Dict[str, int]:
    stats: Counter = Counter()
    run_id = db.start_run("crawl")
    items = discover(settings, client, seeds, max_pages, max_items, stats)
    with ThreadPoolExecutor(max_workers=max(1, settings.concurrency)) as pool:
        for status in pool.map(lambda i: process_item(i, settings, client, db), items):
            stats["errors" if status == "error" else status] += 1
    result = dict(stats)
    db.finish_run(run_id, result)
    log.info("crawl_finished", extra=result)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scraper.crawl", description=__doc__)
    ap.add_argument("--seed-url", action="append", dest="seeds", help="repeatable; default: SEED_URLS")
    ap.add_argument("--max-pages", type=int, help="listing pages per seed (default: MAX_PAGES)")
    ap.add_argument("--max-items", type=int, help="items per run (default: MAX_ITEMS_PER_RUN)")
    args = ap.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    settings.ensure_dirs()
    seeds = args.seeds or settings.seed_url_list
    with PoliteClient(settings) as client, Database(settings.database_path) as db:
        stats = crawl(
            settings,
            seeds,
            args.max_pages or settings.max_pages,
            args.max_items or settings.max_items_per_run,
            client,
            db,
        )
    print(stats)
    return 1 if stats.get("errors") and not stats.get("new") and not stats.get("unchanged") else 0


if __name__ == "__main__":
    sys.exit(main())
