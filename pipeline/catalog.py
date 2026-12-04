"""datasets/catalog.json: counts by category/date + a manifest of produced files."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

import pandas as pd

from common.hashing import sha256_file


def _counts(series: pd.Series) -> Dict[str, int]:
    return {str(k): int(v) for k, v in series.fillna("unknown").value_counts().sort_index().items()}


def manifest(paths: Iterable[Path], root: Path) -> list:
    out = []
    for p in paths:
        if not p.exists():
            continue
        entry: Dict[str, Any] = {
            "path": p.relative_to(root).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),  # streamed: mospi.db / chunks.parquet can be large
        }
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            entry["rows"] = int(pq.ParquetFile(p).metadata.num_rows)  # no need to load the data
        out.append(entry)
    return out


def build_catalog(
    docs: pd.DataFrame,
    files: pd.DataFrame,
    tables: pd.DataFrame,
    chunks: pd.DataFrame,
    validation: Dict[str, Any],
    artifact_paths: Iterable[Path],
    root: Path,
) -> Dict[str, Any]:
    dates = (
        pd.to_datetime(docs["date_published"], errors="coerce")
        if len(docs)
        else pd.Series(dtype="datetime64[ns]")
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": {"documents": len(docs), "files": len(files), "tables": len(tables), "chunks": len(chunks)},
        "documents_by_category": _counts(docs["category"]) if len(docs) else {},
        "documents_by_subject": _counts(docs["subject"]) if len(docs) else {},
        "documents_by_year": _counts(dates.dt.year.astype("Int64").astype(str)) if len(docs) else {},
        "documents_by_month": _counts(dates.dt.strftime("%Y-%m")) if len(docs) else {},
        "files_by_type": _counts(files["file_type"]) if len(files) else {},
        "files_by_status": _counts(files["status"]) if len(files) else {},
        "chunks_by_source_type": _counts(chunks["source_type"]) if len(chunks) else {},
        "validation": {k: validation[k] for k in ("input_rows", "valid_rows", "dropped", "warnings")},
        "manifest": manifest(artifact_paths, root),
    }


def write_catalog(catalog: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
