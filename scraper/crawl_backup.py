"""Discovery + incremental fetch of listing and detail pages.

python -m scraper.crawl --seed-url https://www.mospi.gov.in/publications-reports --max-pages 5
"""

from __future__ import annotations

import argparse
import sys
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
    seeds: Sequence[str],
    max_pages: int,
    max_items: int,
    stats: Counter,
) -> Dict[str, ListingItem]:
    items: Dict[str, ListingItem] = {}
    for seed in seeds:
        url: Optional[str] = seed
        visited: set[str] = set()
        page_no = 0
        while url and page_no < max_pages and len(items) < max_items:
            if url in visited:
                break
            visited.add(url)
            page_no += 1
            try:
                res = client.get_html(url)
            except FetchError as exc:
                log.error(
                    "listing_fetch_failed", extra={"url": url, "status": exc.status, "reason": exc.reason}
                )
                stats["errors"] += 1
                break
            stats["listing_pages"] += 1
            page = parse_listing(res.text(), res.final_url, **settings_listing_args(settings))
            fresh = [i for i in page.items if i.url not in items]
            if not page.items:
                log.warning(
                    "no_items_on_listing_page",
                    extra={
                        "url": url,
                        "hint": "set ITEM_SELECTOR or USE_PLAYWRIGHT=true if the page is JS-rendered",
                    },
                )
            for item in fresh:
                if len(items) < max_items:
                    items[item.url] = item
            next_url = page.next_url
            if not next_url and settings.pagination_param and fresh:
                next_url = _with_page_param(seed, settings.pagination_param, page_no + 1)
            if not fresh:
                break  # pagination exhausted / loop protection
            url = next_url
    stats["items_found"] = len(items)
    return items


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
        for status in pool.map(lambda i: process_item(i, settings, client, db), items.values()):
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
