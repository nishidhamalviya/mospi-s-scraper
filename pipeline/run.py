"""One-shot ETL: SQLite -> validate -> Parquet -> chunks -> catalog -> BM25 index.

python -m pipeline.run [--no-index]      (or: make etl)
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
from typing import Any, Callable, Dict, Optional, Sequence

import pandas as pd

from common.config import Settings, get_settings
from common.logging import configure_logging, get_logger
from pipeline.catalog import build_catalog, write_catalog
from pipeline.chunk import build_chunks
from pipeline.validate import validate_documents

log = get_logger("pipeline.run")


def _load(settings: Settings) -> Dict[str, pd.DataFrame]:
    if not settings.database_path.exists():  # sqlite3.connect would silently create an empty DB
        raise FileNotFoundError(f"{settings.database_path} not found - run the crawler first (make crawl)")
    with closing(sqlite3.connect(str(settings.database_path))) as con:
        return {
            name: pd.read_sql_query(f"SELECT * FROM {name}", con) for name in ("documents", "files", "tables")
        }


def _url_checker(settings: Settings) -> Optional[Callable[[str], bool]]:
    if not settings.validate_urls_reachable:
        return None
    import httpx

    def check(url: str) -> bool:
        try:
            r = httpx.head(
                url, follow_redirects=True, timeout=15, headers={"User-Agent": settings.user_agent}
            )
            return r.status_code < 400
        except httpx.HTTPError:
            return False

    return check


def run(settings: Settings, index: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    settings.ensure_dirs()
    raw = _load(settings)
    docs, report = validate_documents(raw["documents"], settings.strict_dates, _url_checker(settings))
    if docs.empty:
        raise RuntimeError("no valid documents - run the crawler first (make crawl)")
    ids = set(docs["id"])
    files = raw["files"][raw["files"]["document_id"].isin(ids)].reset_index(drop=True)
    tables = raw["tables"][raw["tables"]["document_id"].isin(ids)].reset_index(drop=True)
    chunks = build_chunks(docs, files, tables, settings)

    out = settings.processed_dir
    artifacts = {
        "documents.parquet": docs.drop(columns=["body_text"]),
        "files.parquet": files,
        "tables.parquet": tables,
        "chunks.parquet": chunks,
    }
    for name, frame in artifacts.items():
        # small row groups let the indexer stream chunks.parquet instead of decoding it in one piece
        frame.to_parquet(out / name, index=False, row_group_size=2000)
    (out / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    paths = [out / n for n in artifacts] + [out / "validation_report.json", settings.database_path]
    catalog = build_catalog(docs, files, tables, chunks, report, paths, settings.data_dir)
    write_catalog(catalog, out / "datasets" / "catalog.json")

    result: Dict[str, Any] = {
        "documents": len(docs),
        "files": len(files),
        "tables": len(tables),
        "chunks": len(chunks),
        "dropped": report["dropped"],
    }
    if index:
        from pipeline.index import build_index

        result["index"] = build_index(settings)
    result["seconds"] = round(time.time() - t0, 1)
    log.info("etl_finished", extra=result)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pipeline.run")
    ap.add_argument("--no-index", action="store_true", help="skip building the BM25 index")
    args = ap.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    print(json.dumps(run(settings, index=not args.no_index), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
