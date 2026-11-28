"""Lightweight, explicit data-quality checks (a custom validator instead of Great Expectations)."""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

_URL = re.compile(r"^https?://[^\s/$.?#].[^\s]*$", re.I)
_NORM = re.compile(r"[^a-z0-9]+")


def _norm_title(title: str) -> str:
    return _NORM.sub(" ", (title or "").lower()).strip()


def valid_iso_date(value: Any) -> bool:
    try:
        d = date.fromisoformat(str(value))
    except (TypeError, ValueError):
        return False
    return 1950 <= d.year <= date.today().year + 1


def validate_documents(
    docs: pd.DataFrame,
    strict_dates: bool = False,
    url_checker: Optional[Callable[[str], bool]] = None,
    max_issues: int = 200,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Return (clean_docs, report). Critical failures drop a row; soft failures only warn.

    Critical: empty title, malformed URL, duplicates (by url / hash / title+date),
              unreachable URL (only if a checker is supplied).
    Soft:     missing/invalid date (critical when strict_dates=True).
    """
    issues: List[Dict[str, str]] = []
    dropped: Dict[str, int] = {}

    def flag(doc_id: str, problem: str, drop: bool) -> None:
        if len(issues) < max_issues:
            issues.append({"doc_id": doc_id, "problem": problem, "action": "dropped" if drop else "warning"})
        if drop:
            dropped[problem] = dropped.get(problem, 0) + 1

    if docs.empty:
        return docs.copy(), {"input_rows": 0, "valid_rows": 0, "dropped": {}, "warnings": {}, "issues": []}

    docs = docs.sort_values("created_at").reset_index(drop=True)
    keep: List[bool] = [True] * len(docs)
    warnings: Dict[str, int] = {}
    seen_url: set = set()
    seen_hash: set = set()
    seen_title_date: set = set()
    date_ok = []

    for i, (_, row) in enumerate(docs.iterrows()):
        doc_id = str(row["id"])
        title = str(row.get("title") or "").strip()
        url = str(row.get("url") or "")
        ok_date = valid_iso_date(row.get("date_published"))
        date_ok.append(ok_date)
        problem = None
        if len(title) < 3:
            problem = "empty_title"
        elif not _URL.match(url):
            problem = "invalid_url"
        elif url in seen_url:
            problem = "duplicate_url"
        elif row.get("hash") in seen_hash:
            problem = "duplicate_content_hash"
        elif (_norm_title(title), row.get("date_published")) in seen_title_date:
            problem = "duplicate_title_and_date"
        elif not ok_date and strict_dates:
            problem = "invalid_date"
        elif url_checker is not None and not url_checker(url):
            problem = "unreachable_url"
        if problem:
            keep[i] = False
            flag(doc_id, problem, drop=True)
            continue
        if not ok_date:
            warnings["missing_or_invalid_date"] = warnings.get("missing_or_invalid_date", 0) + 1
            flag(doc_id, "missing_or_invalid_date", drop=False)
        seen_url.add(url)
        seen_hash.add(row.get("hash"))
        seen_title_date.add((_norm_title(title), row.get("date_published")))

    clean = docs[pd.Series(keep, index=docs.index)].copy()
    clean["date_valid"] = [ok for ok, k in zip(date_ok, keep) if k]
    report = {
        "input_rows": int(len(docs)),
        "valid_rows": int(len(clean)),
        "dropped": dropped,
        "warnings": warnings,
        "issues": issues,
    }
    return clean.reset_index(drop=True), report
