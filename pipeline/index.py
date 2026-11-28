"""Embed chunks and build the vector index.   python -m pipeline.index"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence

import pandas as pd

from common.config import Settings, get_settings
from common.logging import configure_logging, get_logger
from rag.embeddings import get_embedder
from rag.vectorstore import VectorIndex
from scraper.normalize import sha256_bytes

log = get_logger("pipeline.index")


def build_index(settings: Settings) -> Dict[str, Any]:
    chunks_path = settings.processed_dir / "chunks.parquet"
    if not chunks_path.exists():
        raise FileNotFoundError(f"{chunks_path} not found - run `python -m pipeline.run` first")
    chunks = pd.read_parquet(chunks_path)
    if chunks.empty:
        raise ValueError("no chunks to index")
    embedder = get_embedder(settings)
    texts = [f"{t}\n{c}" for t, c in zip(chunks["title"], chunks["text"])]  # title gives context
    vectors = embedder.encode_documents(texts)
    index = VectorIndex.build(vectors)
    index.save(settings.index_dir)
    meta = {
        "n_chunks": int(len(chunks)),
        "dim": int(vectors.shape[1]),
        "backend": settings.embedding_backend,
        "model": settings.embedding_model,
        "chunks_sha256": sha256_bytes(chunks_path.read_bytes()),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (settings.index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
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
