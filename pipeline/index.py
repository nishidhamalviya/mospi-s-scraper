
"""Build a lightweight BM25 keyword index."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence

import pandas as pd

from common.config import Settings, get_settings
from common.logging import configure_logging, get_logger
from rag.bm25 import BM25Index
from scraper.normalize import sha256_bytes

log = get_logger("pipeline.index")


def build_index(settings: Settings) -> Dict[str, Any]:
    chunks_path = settings.processed_dir / "chunks.parquet"

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"{chunks_path} not found - run `python -m pipeline.run` first"
        )

    chunks = pd.read_parquet(chunks_path)

    if chunks.empty:
        raise ValueError("no chunks to index")

    texts = [
        f"{title}\n{text}"
        for title, text in zip(chunks["title"], chunks["text"])
    ]

    index = BM25Index(texts)
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    index.save(settings.index_dir / "bm25.json")

    meta = {
        "n_chunks": int(len(chunks)),
        "backend": "bm25",
        "model": "BM25",
        "chunks_sha256": sha256_bytes(chunks_path.read_bytes()),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    (settings.index_dir / "meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    log.info("index_built", extra=meta)
    return meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    settings.ensure_dirs()
    print(build_index(settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
