"""Build the lightweight BM25 keyword index (+ on-disk chunk store) from chunks.parquet.

python -m pipeline.index            (or: make index)

Layout written under ``<DATA_DIR>/processed/index/``::

    meta.json                  <- pointer to the live version + consistency info (written last)
    bm25-<stamp>-<sha8>/
        postings.npz           <- BM25 inverted index (see rag/bm25.py)
        vocab.txt
        docmap.npy             <- int32 document code per chunk row (per-document result caps)
        chunks.sqlite          <- chunk text + citation metadata, fetched by row number

Each build goes to a *new* directory and ``meta.json`` is swapped atomically at the end, so a running API
keeps serving the previous version until it reloads, and nothing that is open is ever overwritten (this
matters on Windows). Older versions are pruned, keeping the previous one for in-flight requests.

Memory: chunks.parquet is streamed in record batches; peak RSS for 19,674 chunks is ~250 MB, and the API
runs this in a *child process* so the server's own memory is unaffected and fully released afterwards.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np

from common.config import Settings, get_settings
from common.hashing import sha256_file
from common.logging import configure_logging, get_logger
from rag.bm25 import BM25Index
from rag.chunkstore import COLUMNS, STORE_FILE, StoreWriter

log = get_logger("pipeline.index")

INDEX_FORMAT = 2
DOCMAP_FILE = "docmap.npy"
LEGACY_FILES = ("bm25.json",)  # the pre-v2 BM25 dump; FAISS files are not touched here
_REQUIRED = ("chunk_id", "doc_id", "text")


def _iter_rows(chunks_path: Path, batch_size: int = 512) -> Iterator[Dict[str, Any]]:
    import pyarrow as pa  # only the indexer needs pyarrow; the API process never imports it
    import pyarrow.parquet as pq

    # The system allocator hands memory back to the OS (mimalloc/jemalloc pools keep it), and
    # unbuffered reads avoid materialising the whole (single) row group up front.
    pa.set_memory_pool(pa.system_memory_pool())
    pf = pq.ParquetFile(chunks_path, buffer_size=1 << 20, pre_buffer=False)
    names = set(pf.schema_arrow.names)
    missing = [c for c in _REQUIRED if c not in names]
    if missing:
        raise ValueError(f"chunks.parquet is missing columns: {missing}")
    wanted = [c for c in (*COLUMNS, "text") if c in names]
    for batch in pf.iter_batches(batch_size=batch_size, columns=wanted):
        yield from batch.to_pylist()


def _prune(index_dir: Path, keep: Sequence[str]) -> None:
    for child in index_dir.iterdir():
        if child.is_dir() and child.name.startswith("bm25-") and child.name not in keep:
            shutil.rmtree(child, ignore_errors=True)  # Windows: an open file just leaves it for next time
        elif child.is_file() and child.name in LEGACY_FILES:
            try:
                child.unlink()
            except OSError:
                pass


def build_index(settings: Settings, prune: bool = True) -> Dict[str, Any]:
    chunks_path = settings.processed_dir / "chunks.parquet"
    if not chunks_path.exists():
        raise FileNotFoundError(f"{chunks_path} not found - run `python -m pipeline.run` first")

    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    meta_path = index_dir / "meta.json"
    previous: Optional[str] = None
    if meta_path.exists():
        try:
            previous = json.loads(meta_path.read_text(encoding="utf-8")).get("dir")
        except (OSError, ValueError):
            previous = None

    sha = sha256_file(chunks_path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    version = f"bm25-{stamp}-{sha[:8]}"
    tmp_dir = index_dir / f"{version}.tmp"
    final_dir = index_dir / version
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)

    doc_codes: Dict[str, int] = {}
    docmap: List[int] = []
    writer = StoreWriter(tmp_dir / STORE_FILE)

    def texts() -> Iterator[str]:
        # a single streaming pass feeds the tokenizer, the doc map and the SQLite chunk store
        for row in _iter_rows(chunks_path):
            docmap.append(doc_codes.setdefault(str(row["doc_id"]), len(doc_codes)))
            writer.add(row)
            yield f"{row.get('title') or ''}\n{row.get('text') or ''}"  # same text as the v1 index

    try:
        index = BM25Index.build(texts())
        n_store = writer.close()
        if index.n == 0:
            raise ValueError("no chunks to index")
        index.save(tmp_dir)
        np.save(tmp_dir / DOCMAP_FILE, np.asarray(docmap, dtype=np.int32))
        if n_store != index.n or len(docmap) != index.n:
            raise RuntimeError(f"row count mismatch: index={index.n} store={n_store} docmap={len(docmap)}")
        n_terms, n_postings, k1, b = index.n_terms, index.n_postings, index.k1, index.b
        del index
        os.replace(tmp_dir, final_dir)
    except BaseException:
        writer.abort()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    meta = {
        "backend": "bm25",
        "model": "BM25",
        "format": INDEX_FORMAT,
        "dir": version,
        "n_chunks": int(n_store),
        "n_documents": len(doc_codes),
        "n_terms": n_terms,
        "n_postings": n_postings,
        "k1": k1,
        "b": b,
        "chunks_sha256": sha,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp_meta = index_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_path)  # atomic switch to the new version
    if prune:
        _prune(index_dir, keep=[version] + ([previous] if previous else []))
    log.info("index_built", extra=meta)
    return meta


def ensure_index(settings: Settings) -> Dict[str, Any]:
    """Load-check the current index; rebuild only if it is missing, legacy or stale (used at deploy time)."""
    from rag.retriever import IndexNotBuilt, Retriever

    try:
        retriever = Retriever(settings)
        retriever.load()
        return {"status": "ok", "chunks": retriever.size, "dir": retriever.meta.get("dir")}
    except IndexNotBuilt as exc:
        log.warning("index_needs_rebuild", extra={"reason": str(exc)})
        return {"status": "rebuilt", **build_index(settings)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m pipeline.index")
    ap.add_argument("--ensure", action="store_true", help="only rebuild if the index is missing/stale/legacy")
    args = ap.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    settings.ensure_dirs()
    result = ensure_index(settings) if args.ensure else build_index(settings)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
