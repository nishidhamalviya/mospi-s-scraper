"""Print a run summary of what is in the database.

python -m scraper.report [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Optional, Sequence

from common.config import get_settings
from scraper.db import Database


def build_report(db: Database) -> Dict[str, Any]:
    def one(sql: str) -> int:
        return int(db.query(sql)[0][0])

    def group(sql: str) -> Dict[str, int]:
        return {str(r[0]): int(r[1]) for r in db.query(sql)}

    return {
        "documents": one("SELECT COUNT(*) FROM documents"),
        "files": one("SELECT COUNT(*) FROM files"),
        "tables": one("SELECT COUNT(*) FROM tables"),
        "documents_by_category": group("SELECT category, COUNT(*) FROM documents GROUP BY 1 ORDER BY 2 DESC"),
        "files_by_status": group("SELECT status, COUNT(*) FROM files GROUP BY 1"),
        "date_range": [
            db.query("SELECT MIN(date_published), MAX(date_published) FROM documents")[0][0],
            db.query("SELECT MIN(date_published), MAX(date_published) FROM documents")[0][1],
        ],
        "recent_runs": [
            dict(r)
            for r in db.query(
                "SELECT id, kind, started_at, finished_at, stats_json FROM runs ORDER BY id DESC LIMIT 5"
            )
        ],
        "recent_file_errors": [
            dict(r)
            for r in db.query(
                "SELECT file_url, error FROM files WHERE status='error' ORDER BY created_at DESC LIMIT 5"
            )
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scraper.report")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    settings = get_settings()
    with Database(settings.database_path) as db:
        report = build_report(db)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0
    print(f"Documents: {report['documents']}   Files: {report['files']}   Tables: {report['tables']}")
    print(f"Date range: {report['date_range'][0]} -> {report['date_range'][1]}")
    print("By category:", report["documents_by_category"])
    print("Files by status:", report["files_by_status"])
    for run in report["recent_runs"]:
        print(
            f"  run #{run['id']} {run['kind']:<6} {run['started_at']} -> {run['finished_at']} {run['stats_json']}"
        )
    for err in report["recent_file_errors"]:
        print("  ERROR", err["file_url"], err["error"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
