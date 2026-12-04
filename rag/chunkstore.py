"""Read-only SQLite store with the chunk text + citation metadata, keyed by chunk row number.

The API used to keep the whole ``chunks.parquet`` in a pandas DataFrame (~200 MB RSS incl. pyarrow) just to
look up ~5 rows per question. Rows now live on disk (text zlib-compressed) and are fetched by row number.
The API process therefore never imports pandas/pyarrow.
"""

from __future__ import annotations

import sqlite3
import zlib
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

STORE_FILE = "chunks.sqlite"

COLUMNS = ("chunk_id", "doc_id", "title", "url", "date_published", "category", "source_type", "page")

_SCHEMA = """
CREATE TABLE chunks (
    row INTEGER PRIMARY KEY,
    chunk_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    title TEXT,
    url TEXT,
    date_published TEXT,
    category TEXT,
    source_type TEXT,
    page INTEGER,
    text BLOB NOT NULL
);
"""


def _clean(value: Any) -> Any:
    """None for NaN/NaT/empty-ish values coming out of pandas/pyarrow."""
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


class StoreWriter:
    """Incremental writer: rows are numbered 0..N-1 in the order they are added."""

    def __init__(self, path: Path, batch_size: int = 500):
        if path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(path))
        self._con.execute("PRAGMA journal_mode=OFF")
        self._con.execute("PRAGMA synchronous=OFF")
        self._con.executescript(_SCHEMA)
        self._batch: list = []
        self._batch_size = batch_size
        self.count = 0

    def add(self, row: Dict[str, Any]) -> None:
        page = _clean(row.get("page"))
        self._batch.append(
            (
                self.count,
                str(row["chunk_id"]),
                str(row["doc_id"]),
                _clean(row.get("title")),
                _clean(row.get("url")),
                _clean(row.get("date_published")),
                _clean(row.get("category")),
                _clean(row.get("source_type")),
                None if page is None else int(page),
                zlib.compress(str(row.get("text") or "").encode("utf-8"), 6),
            )
        )
        self.count += 1
        if len(self._batch) >= self._batch_size:
            self._flush()

    def _flush(self) -> None:
        if self._batch:
            self._con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)", self._batch)
            self._batch.clear()

    def close(self) -> int:
        self._flush()
        self._con.commit()
        self._con.close()
        return self.count

    def abort(self) -> None:
        try:
            self._con.close()
        except sqlite3.Error:
            pass


def write_store(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    writer = StoreWriter(path)
    try:
        for row in rows:
            writer.add(row)
    except BaseException:
        writer.abort()
        raise
    return writer.close()


class ChunkStore:
    def __init__(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(path)
        self.path = path
        # immutable=1: no locks/journal; safe on read-only filesystems and with concurrent readers
        self._uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        self.size = self._count()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._uri, uri=True, check_same_thread=False)

    def _count(self) -> int:
        with closing(self._connect()) as con:
            return int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def get_many(self, rows: Sequence[int]) -> Dict[int, Dict[str, Any]]:
        """Fetch rows by number. A short-lived connection per call keeps this thread-safe."""
        if not rows:
            return {}
        marks = ",".join("?" * len(rows))
        with closing(self._connect()) as con:
            cur = con.execute(
                f"SELECT row, {', '.join(COLUMNS)}, text FROM chunks WHERE row IN ({marks})",
                [int(r) for r in rows],
            )
            out: Dict[int, Dict[str, Any]] = {}
            for rec in cur.fetchall():
                item = dict(zip(COLUMNS, rec[1:-1]))
                item["text"] = zlib.decompress(rec[-1]).decode("utf-8")
                out[int(rec[0])] = item
        return out

    def get(self, row: int) -> Optional[Dict[str, Any]]:
        return self.get_many([row]).get(row)
