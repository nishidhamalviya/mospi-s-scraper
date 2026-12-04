"""SQLite storage: documents / files / tables (+ http_cache, runs)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from scraper.models import Document, TableData
from scraper.normalize import now_iso, short_id

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    url TEXT NOT NULL UNIQUE,
    date_published TEXT,
    summary TEXT,
    category TEXT,
    subject TEXT,
    hash TEXT NOT NULL,
    body_text TEXT,
    file_links TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id),
    file_url TEXT NOT NULL,
    file_path TEXT,
    file_hash TEXT,
    file_type TEXT,
    pages INTEGER,
    text_path TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (document_id, file_url)
);
CREATE TABLE IF NOT EXISTS tables (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id),
    source_file_id TEXT REFERENCES files(id),
    page INTEGER,
    table_json TEXT NOT NULL,
    n_rows INTEGER,
    n_cols INTEGER,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS http_cache (
    url TEXT PRIMARY KEY, etag TEXT, last_modified TEXT, content_hash TEXT, fetched_at TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT, started_at TEXT, finished_at TEXT, stats_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_files_status ON files(status);
CREATE INDEX IF NOT EXISTS idx_docs_date ON documents(date_published);
"""


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._con.executescript(SCHEMA)
            self._con.commit()

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------------- documents
    def upsert_document(self, doc: Document) -> str:
        """Insert/update a document. Returns 'new', 'updated' or 'unchanged'."""
        from scraper.parsers import file_type  # local import avoids cycles

        now = now_iso()
        with self._lock:
            row = self._con.execute("SELECT hash FROM documents WHERE id=?", (doc.id,)).fetchone()
            if row is None:
                status = "new"
                self._con.execute(
                    "INSERT INTO documents (id,title,url,date_published,summary,category,subject,"
                    "hash,body_text,file_links,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        doc.id,
                        doc.title,
                        doc.url,
                        doc.date_published,
                        doc.summary,
                        doc.category,
                        doc.subject,
                        doc.hash,
                        doc.body_text,
                        json.dumps(doc.file_links),
                        now,
                        now,
                    ),
                )
            elif row["hash"] != doc.hash:
                status = "updated"
                self._con.execute(
                    "UPDATE documents SET title=?,date_published=?,summary=?,category=?,subject=?,"
                    "hash=?,body_text=?,file_links=?,updated_at=? WHERE id=?",
                    (
                        doc.title,
                        doc.date_published,
                        doc.summary,
                        doc.category,
                        doc.subject,
                        doc.hash,
                        doc.body_text,
                        json.dumps(doc.file_links),
                        now,
                        doc.id,
                    ),
                )
            else:
                status = "unchanged"
            if status != "unchanged":
                for link in doc.file_links:
                    self._con.execute(
                        "INSERT OR IGNORE INTO files (id,document_id,file_url,file_type,status,created_at)"
                        " VALUES (?,?,?,?,?,?)",
                        (short_id(doc.id, link), doc.id, link, file_type(link), "pending", now),
                    )
            self._con.commit()
            return status

    # ----------------------------------------------------------------- http cache
    def get_cache(self, url: str) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._con.execute("SELECT * FROM http_cache WHERE url=?", (url,)).fetchone()

    def set_cache(
        self, url: str, etag: Optional[str], last_modified: Optional[str], content_hash: str
    ) -> None:
        with self._lock:
            self._con.execute(
                "INSERT INTO http_cache (url,etag,last_modified,content_hash,fetched_at) VALUES (?,?,?,?,?)"
                " ON CONFLICT(url) DO UPDATE SET etag=excluded.etag,"
                " last_modified=excluded.last_modified, content_hash=excluded.content_hash,"
                " fetched_at=excluded.fetched_at",
                (url, etag, last_modified, content_hash, now_iso()),
            )
            self._con.commit()

    # ------------------------------------------------------------------- files
    def pending_files(
        self, limit: int, include_done: bool = False, retry_errors: bool = False
    ) -> List[sqlite3.Row]:
        statuses = ["pending"] + (["done"] if include_done else []) + (["error"] if retry_errors else [])
        marks = ",".join("?" * len(statuses))
        with self._lock:
            return self._con.execute(
                f"SELECT * FROM files WHERE status IN ({marks}) ORDER BY created_at LIMIT ?",
                (*statuses, limit),
            ).fetchall()

    def update_file(self, file_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ",".join(f"{k}=?" for k in fields)
        with self._lock:
            self._con.execute(f"UPDATE files SET {cols} WHERE id=?", (*fields.values(), file_id))
            self._con.commit()

    def replace_tables(self, file_id: str, document_id: str, tables: Sequence[TableData]) -> None:
        now = now_iso()
        with self._lock:
            self._con.execute("DELETE FROM tables WHERE source_file_id=?", (file_id,))
            for i, t in enumerate(tables):
                self._con.execute(
                    "INSERT INTO tables (id,document_id,source_file_id,page,table_json,n_rows,n_cols,created_at)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (
                        short_id(file_id, str(i), str(t.page)),
                        document_id,
                        file_id,
                        t.page,
                        json.dumps(t.rows, ensure_ascii=False),
                        t.n_rows,
                        t.n_cols,
                        now,
                    ),
                )
            self._con.commit()

    # -------------------------------------------------------------------- runs
    def start_run(self, kind: str) -> int:
        with self._lock:
            cur = self._con.execute("INSERT INTO runs (kind,started_at) VALUES (?,?)", (kind, now_iso()))
            self._con.commit()
            return int(cur.lastrowid or 0)

    def finish_run(self, run_id: int, stats: Dict[str, Any]) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE runs SET finished_at=?, stats_json=? WHERE id=?",
                (now_iso(), json.dumps(stats), run_id),
            )
            self._con.commit()

    # ------------------------------------------------------------------ queries
    def query(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        with self._lock:
            return self._con.execute(sql, params).fetchall()
