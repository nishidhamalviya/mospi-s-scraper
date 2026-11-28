"""Top-k / MMR retrieval over the chunk index, with provenance for citations."""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from common.config import Settings
from common.logging import get_logger
from rag.embeddings import get_embedder
from rag.vectorstore import VectorIndex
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
    """Maximal Marginal Relevance over candidates. Returns indices into `rel`/`vecs`."""
    selected: List[int] = []
    per_doc: Dict[str, int] = {}
    remaining = list(range(len(rel)))
    while remaining and len(selected) < k:
        best, best_score = -1, -1e9
        for i in remaining:
            if doc_ids is not None and max_per_doc and per_doc.get(doc_ids[i], 0) >= max_per_doc:
                continue
            redundancy = max((float(vecs[i] @ vecs[j]) for j in selected), default=0.0)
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
        self._lock = threading.RLock()
        self._index: Optional[VectorIndex] = None
        self._chunks: Optional[pd.DataFrame] = None

    # ---------------------------------------------------------------- loading
    def load(self) -> None:
        chunks_path = self.s.processed_dir / "chunks.parquet"
        meta_path = self.s.index_dir / "meta.json"
        if not (chunks_path.exists() and meta_path.exists() and (self.s.index_dir / "vectors.npy").exists()):
            raise IndexNotBuilt("vector index not found - run `make etl` or POST /ingest")
        meta = json.loads(meta_path.read_text())
        if meta["chunks_sha256"] != sha256_bytes(chunks_path.read_bytes()):
            raise IndexNotBuilt(
                "index is stale (chunks changed since indexing) - run `make index` or POST /ingest"
            )
        with self._lock:
            self._chunks = pd.read_parquet(chunks_path).reset_index(drop=True)
            self._index = VectorIndex.load(self.s.index_dir)
        log.info("index_loaded", extra={"chunks": len(self._chunks)})

    def reload(self) -> int:
        self.load()
        return self.size

    @property
    def loaded(self) -> bool:
        return self._index is not None

    @property
    def size(self) -> int:
        return 0 if self._chunks is None else len(self._chunks)

    # --------------------------------------------------------------- retrieval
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
        use_mmr = self.s.use_mmr if use_mmr is None else use_mmr
        fetch_k = max(fetch_k or self.s.fetch_k, k)
        lam = self.s.mmr_lambda if mmr_lambda is None else mmr_lambda

        q = get_embedder(self.s).encode_query(query)
        ids, scores = self._index.search(q, fetch_k)
        if len(ids) == 0:
            return []
        doc_ids = [str(self._chunks.at[int(i), "doc_id"]) for i in ids]
        order: List[int]
        if use_mmr:
            order = mmr(scores, self._index.vectors[ids], k, lam, doc_ids, self.s.max_chunks_per_doc)
        else:
            order = []
            per_doc: Dict[str, int] = {}
            for pos, d in enumerate(doc_ids):
                if self.s.max_chunks_per_doc and per_doc.get(d, 0) >= self.s.max_chunks_per_doc:
                    continue
                per_doc[d] = per_doc.get(d, 0) + 1
                order.append(pos)
                if len(order) == k:
                    break
        out: List[RetrievedChunk] = []
        for pos in order:
            score = float(scores[pos])
            if score < self.s.min_score:
                continue
            row = self._chunks.iloc[int(ids[pos])]
            out.append(
                RetrievedChunk(
                    chunk_id=str(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    title=str(row["title"]),
                    url=str(row["url"]),
                    date_published=row.get("date_published"),
                    category=row.get("category"),
                    source_type=str(row["source_type"]),
                    page=None if pd.isna(row["page"]) else int(row["page"]),
                    text=str(row["text"]),
                    score=score,
                )
            )
        return out
