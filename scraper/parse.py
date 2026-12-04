"""Download PDFs, extract text + tables.

python -m scraper.parse [--max-files 25] [--refresh] [--retry-errors]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pdfplumber

from common.config import Settings, get_settings
from common.logging import configure_logging, get_logger
from scraper.db import Database
from scraper.http import FetchError, PoliteClient
from scraper.models import PdfExtract, TableData
from scraper.normalize import clean_text, sha256_bytes

log = get_logger("scraper.parse")
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def clean_table(raw: List[List[Optional[str]]]) -> List[List[str]]:
    rows = [[clean_text(c) for c in row] for row in raw if row]
    return [r for r in rows if any(r)]


def extract_pdf(path: Path, max_tables: int = 5) -> PdfExtract:
    """Text for every page (joined by form feed) and up to `max_tables` real tables."""
    texts: List[str] = []
    tables: List[TableData] = []
    with pdfplumber.open(path) as pdf:
        n_pages = len(pdf.pages)
        for number, page in enumerate(pdf.pages, start=1):
            try:
                texts.append(page.extract_text() or "")
                if len(tables) < max_tables:
                    for raw in page.extract_tables():
                        rows = clean_table(raw)
                        if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                            tables.append(TableData(page=number, rows=rows))
                            if len(tables) >= max_tables:
                                break
            finally:
                # pdfplumber caches every parsed page's layout objects on the document; without this a
                # several-hundred-page MoSPI report grows to hundreds of MB during extraction
                page.close()
        return PdfExtract(pages=n_pages, text="\f".join(texts), tables=tables)


def _rel(settings: Settings, path: Path) -> str:
    return path.relative_to(settings.data_dir).as_posix()


def process_file(
    row: Dict[str, object], settings: Settings, client: PoliteClient, db: Database, refresh: bool
) -> str:
    file_id, doc_id, url = str(row["id"]), str(row["document_id"]), str(row["file_url"])
    if row["file_type"] != "pdf":
        db.update_file(file_id, status="skipped", error="only PDFs are downloaded")
        return "skipped"
    try:
        res = client.get(url, max_bytes=settings.max_pdf_mb * 1024 * 1024)
    except FetchError as exc:
        db.update_file(file_id, status="error", error=f"{exc.reason} (status={exc.status})")
        return "error"
    digest = sha256_bytes(res.content)
    if refresh and row["file_hash"] == digest:
        db.update_file(file_id, status="done")
        return "unchanged"
    name = _SAFE.sub("_", Path(url.split("?")[0]).name) or "file.pdf"
    dest = settings.raw_pdf_dir / doc_id / f"{digest[:12]}_{name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(res.content)
    try:
        extract = extract_pdf(dest, settings.max_tables_per_file)
    except Exception as exc:  # noqa: BLE001 - corrupt/encrypted PDFs raise assorted errors
        log.error("pdf_extract_failed", extra={"url": url, "file": str(dest), "reason": str(exc)})
        db.update_file(
            file_id,
            status="error",
            error=f"extract failed: {exc}",
            file_path=_rel(settings, dest),
            file_hash=digest,
        )
        return "error"
    if not extract.text.strip():
        log.warning("pdf_has_no_text_layer", extra={"url": url, "hint": "scanned PDF? OCR not implemented"})
    settings.raw_text_dir.mkdir(parents=True, exist_ok=True)
    text_path = settings.raw_text_dir / f"{file_id}.txt"
    text_path.write_text(extract.text, encoding="utf-8")
    db.update_file(
        file_id,
        status="done",
        error=None,
        file_path=_rel(settings, dest),
        file_hash=digest,
        pages=extract.pages,
        text_path=_rel(settings, text_path),
    )
    db.replace_tables(file_id, doc_id, extract.tables)
    log.info("pdf_parsed", extra={"url": url, "pages": extract.pages, "tables": len(extract.tables)})
    return "parsed"


def parse_pending(
    settings: Settings,
    client: PoliteClient,
    db: Database,
    max_files: int,
    refresh: bool = False,
    retry_errors: bool = False,
) -> Dict[str, int]:
    run_id = db.start_run("parse")
    stats: Dict[str, int] = {}
    for row in db.pending_files(max_files, include_done=refresh, retry_errors=retry_errors):
        status = process_file(dict(row), settings, client, db, refresh)
        stats[status] = stats.get(status, 0) + 1
    db.finish_run(run_id, stats)
    log.info("parse_finished", extra=stats)
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scraper.parse", description=__doc__)
    ap.add_argument("--max-files", type=int)
    ap.add_argument("--refresh", action="store_true", help="re-download finished files, detect changes")
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    settings.ensure_dirs()
    with PoliteClient(settings) as client, Database(settings.database_path) as db:
        stats = parse_pending(
            settings,
            client,
            db,
            args.max_files or settings.max_files_per_run,
            args.refresh,
            args.retry_errors,
        )
    print(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
