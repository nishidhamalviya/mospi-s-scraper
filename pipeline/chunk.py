"""Chunking with document -> chunk lineage.

Token counts are approximated by whitespace-separated words. That is deliberately cheap and
model-agnostic; CHUNK_TOKENS should stay below your embedding model's max sequence length
(bge-small: 512 word-pieces, so ~400 words is a safe default).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd

from common.config import Settings
from scraper.normalize import sha256_bytes

_UNIT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")
CHUNK_COLUMNS = [
    "chunk_id",
    "doc_id",
    "file_id",
    "source_type",
    "chunk_index",
    "page",
    "text",
    "n_tokens",
    "title",
    "url",
    "date_published",
    "category",
    "subject",
]


def estimate_tokens(text: str) -> int:
    return len(text.split())


def chunk_pages(pages: List[str], size: int, overlap: int) -> List[Tuple[str, int]]:
    """Sliding window over words; prefers ending at a sentence boundary. Returns (text, first_page)."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words: List[str] = []
    word_page: List[int] = []
    boundaries: set = set()
    for page_no, page in enumerate(pages, start=1):
        for unit in _UNIT_SPLIT.split(page or ""):
            ws = unit.split()
            if not ws:
                continue
            words.extend(ws)
            word_page.extend([page_no] * len(ws))
            boundaries.add(len(words))
    out: List[Tuple[str, int]] = []
    n, i = len(words), 0
    while i < n:
        end = min(i + size, n)
        if end < n:
            lo = i + int(size * 0.6)
            for b in range(end, lo, -1):
                if b in boundaries:
                    end = b
                    break
        out.append((" ".join(words[i:end]), word_page[i]))
        if end >= n:
            break
        i = max(end - overlap, i + 1)
    return out


def table_to_text(rows: List[List[str]], max_rows: int) -> str:
    lines = [" | ".join(r) for r in rows[:max_rows]]
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows)")
    return "\n".join(lines)


def _records(
    doc: pd.Series,
    file_id: str,
    source_type: str,
    key: str,
    chunks: Iterable[Tuple[str, int]],
    min_tokens: int,
    seen: set,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, (text, page) in enumerate(chunks):
        n = estimate_tokens(text)
        digest = sha256_bytes(text.encode("utf-8"))
        if n < min_tokens or digest in seen:
            continue
        seen.add(digest)
        out.append(
            {
                "chunk_id": f"{doc['id']}-{key}-{idx:04d}",
                "doc_id": doc["id"],
                "file_id": file_id,
                "source_type": source_type,
                "chunk_index": idx,
                "page": page,
                "text": text,
                "n_tokens": n,
                "title": doc["title"],
                "url": doc["url"],
                "date_published": doc.get("date_published"),
                "category": doc.get("category"),
                "subject": doc.get("subject"),
            }
        )
    return out


def build_chunks(
    docs: pd.DataFrame, files: pd.DataFrame, tables: pd.DataFrame, settings: Settings
) -> pd.DataFrame:
    size, overlap, min_tokens = settings.chunk_tokens, settings.chunk_overlap, settings.min_chunk_tokens
    seen: set = set()
    rows: List[Dict[str, Any]] = []
    files_by_doc = {k: g for k, g in files.groupby("document_id")} if len(files) else {}
    tables_by_doc = {k: g for k, g in tables.groupby("document_id")} if len(tables) else {}

    for _, doc in docs.iterrows():
        body = str(doc.get("body_text") or "")
        if body.strip():  # HTML detail-page text (the summary is part of it in practice)
            rows += _records(doc, "", "page", "page", chunk_pages([body], size, overlap), min_tokens, seen)
        for _, f in files_by_doc.get(doc["id"], pd.DataFrame()).iterrows():
            tp = f.get("text_path")
            if not isinstance(tp, str) or not tp:
                continue
            path = Path(settings.data_dir) / tp
            if not path.exists():
                continue
            pages = path.read_text(encoding="utf-8").split("\f")
            rows += _records(
                doc,
                f["id"],
                "pdf",
                f"f{str(f['id'])[:6]}",
                chunk_pages(pages, size, overlap),
                min_tokens,
                seen,
            )
        for _, t in tables_by_doc.get(doc["id"], pd.DataFrame()).iterrows():
            text = table_to_text(json.loads(t["table_json"]), settings.max_table_rows_in_chunk)
            pieces = [(c, int(t["page"] or 0)) for c, _ in chunk_pages([text], size, overlap)]
            rows += _records(
                doc, str(t["source_file_id"] or ""), "table", f"t{str(t['id'])[:6]}", pieces, min_tokens, seen
            )
    return pd.DataFrame(rows, columns=CHUNK_COLUMNS)
