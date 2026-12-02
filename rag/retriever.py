
"""BM25 retrieval over MoSPI chunks, with provenance for citations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from common.config import Settings
from common.logging import get_logger
from rag.bm25 import BM25Index
from scraper.normalize import sha256_bytes

log = get_logger("rag.retriever")


class IndexNotBuilt(RuntimeError):
    pass


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    date_published: Optional[str]
    category: Optional[str]
    source_type: str
    page: Optional[int]
    text: str
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def mmr(
    rel: np.ndarray,
    vecs: np.ndarray,
    k: int,
    lam: float,
    doc_ids: Optional[Sequence[str]] = None,
    max_per_doc: int = 0,
) -> List[int]:
    """Legacy MMR helper retained for existing tests."""
    selected: List[int] = []
    per_doc: Dict[str, int] = {}
    remaining = list(range(len(rel)))

    while remaining and len(selected) < k:
        best, best_score = -1, -1e9

        for i in remaining:
            if doc_ids is not None and max_per_doc and per_doc.get(doc_ids[i], 0) >= max_per_doc:
                continue

            redundancy = max(
                (float(vecs[i] @ vecs[j]) for j in selected),
                default=0.0,
            )
            score = lam * float(rel[i]) - (1 - lam) * redundancy

            if score > best_score:
                best, best_score = i, score

        if best < 0:
            break

        selected.append(best)
        remaining.remove(best)

        if doc_ids is not None:
            per_doc[doc_ids[best]] = per_doc.get(doc_ids[best], 0) + 1

    return selected


class Retriever:
    def __init__(self, settings: Settings):
        self.s = settings
        self._index: Optional[BM25Index] = None
        self._chunks: Optional[pd.DataFrame] = None

    def load(self) -> None:
        chunks_path = self.s.processed_dir / "chunks.parquet"
        meta_path = self.s.index_dir / "meta.json"
        bm25_path = self.s.index_dir / "bm25.json"

        if not chunks_path.exists() or not meta_path.exists() or not bm25_path.exists():
            raise IndexNotBuilt("BM25 index not found - run `python -m pipeline.index`")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if meta.get("backend") != "bm25":
            raise IndexNotBuilt("Old vector index detected - rebuild using `python -m pipeline.index`")

        if meta["chunks_sha256"] != sha256_bytes(chunks_path.read_bytes()):
            raise IndexNotBuilt("Index is stale - rebuild using `python -m pipeline.index`")

        self._chunks = pd.read_parquet(chunks_path).reset_index(drop=True)
        self._index = BM25Index.load(bm25_path)

        if len(self._chunks) != self._index.n:
            self._index = None
            self._chunks = None
            raise IndexNotBuilt("BM25 index and chunk data do not match - rebuild the index")

        log.info("index_loaded", extra={"chunks": len(self._chunks)})

    def reload(self) -> int:
        self._index = None
        self._chunks = None
        self.load()
        return self.size

    @property
    def loaded(self) -> bool:
        return self._index is not None

    @property
    def size(self) -> int:
        return 0 if self._chunks is None else len(self._chunks)

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        use_mmr: Optional[bool] = None,
        fetch_k: Optional[int] = None,
        mmr_lambda: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        if not self.loaded:
            self.load()

        assert self._index is not None and self._chunks is not None

        k = k or self.s.top_k
        fetch_k = max(fetch_k or self.s.fetch_k, k)

        ids, scores = self._index.search(query, fetch_k)

        output: List[RetrievedChunk] = []
        per_doc: Dict[str, int] = {}

        for idx, score in zip(ids, scores):
            row = self._chunks.iloc[int(idx)]
            doc_id = str(row["doc_id"])

            if self.s.max_chunks_per_doc and per_doc.get(doc_id, 0) >= self.s.max_chunks_per_doc:
                continue

            if float(score) < self.s.min_score:
                continue

            per_doc[doc_id] = per_doc.get(doc_id, 0) + 1

            output.append(
                RetrievedChunk(
                    chunk_id=str(row["chunk_id"]),
                    doc_id=doc_id,
                    title=str(row["title"]),
                    url=str(row["url"]),
                    date_published=row.get("date_published"),
                    category=row.get("category"),
                    source_type=str(row["source_type"]),
                    page=None if pd.isna(row["page"]) else int(row["page"]),
                    text=str(row["text"]),
                    score=float(score),
                )
            )

            if len(output) >= k:
                break

        return output
