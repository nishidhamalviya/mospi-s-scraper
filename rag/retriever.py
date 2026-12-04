"""BM25 retrieval over MoSPI chunks, with provenance for citations.

Memory: the API holds only the compact BM25 arrays (~35 MB for 19,674 chunks) plus a per-chunk document code;
chunk text/metadata is read from the on-disk SQLite chunk store for the handful of rows that are returned.
pandas/pyarrow are never imported by the API process.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from common.config import Settings
from common.hashing import sha256_file
from common.logging import get_logger
from common.memory import release_memory
from rag.bm25 import BM25Index
from rag.chunkstore import STORE_FILE, ChunkStore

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


DOCMAP_FILE = "docmap.npy"


class _State:
    """Everything a query needs; replaced as a whole on reload so in-flight queries stay consistent."""

    def __init__(self, index: BM25Index, store: ChunkStore, docmap: np.ndarray, meta: Dict[str, Any]):
        self.index, self.store, self.docmap, self.meta = index, store, docmap, meta


class Retriever:
    def __init__(self, settings: Settings):
        self.s = settings
        self._state: Optional[_State] = None
        self._lock = threading.Lock()
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------ loading
    def _read_state(self) -> _State:
        chunks_path = self.s.processed_dir / "chunks.parquet"
        meta_path = self.s.index_dir / "meta.json"
        if not meta_path.exists():
            raise IndexNotBuilt("BM25 index not found - run `python -m pipeline.index`")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("backend") != "bm25":
            raise IndexNotBuilt("Old vector index detected - rebuild using `python -m pipeline.index`")
        if meta.get("format") != 2 or not meta.get("dir"):
            raise IndexNotBuilt("Legacy bm25.json index detected - rebuild using `python -m pipeline.index`")
        if chunks_path.exists():
            if meta.get("chunks_sha256") != sha256_file(chunks_path):
                raise IndexNotBuilt("Index is stale - rebuild using `python -m pipeline.index`")
        else:  # the chunk store carries everything needed to answer; the parquet is only the ETL source
            log.warning("chunks_parquet_missing_skipping_staleness_check", extra={"path": str(chunks_path)})

        version_dir: Path = self.s.index_dir / str(meta["dir"])
        try:
            index = BM25Index.load(version_dir)
            store = ChunkStore(version_dir / STORE_FILE)
            docmap = np.load(version_dir / DOCMAP_FILE, allow_pickle=False)
        except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
            raise IndexNotBuilt(f"Index files are missing or corrupt ({exc}) - rebuild the index") from exc
        expected = int(meta.get("n_chunks", -1))
        if not (index.n == store.size == len(docmap) == expected):
            raise IndexNotBuilt(
                f"BM25 index and chunk data do not match (index={index.n}, store={store.size}, "
                f"docmap={len(docmap)}, meta={expected}) - rebuild the index"
            )
        return _State(index, store, docmap, meta)

    def load(self) -> None:
        with self._lock:
            try:
                state = self._read_state()
            except IndexNotBuilt as exc:
                self.last_error = str(exc)
                raise
            old, self._state = self._state, state  # atomic swap; in-flight queries keep their own ref
            self.last_error = None
        del old
        release_memory()
        log.info(
            "index_loaded",
            extra={"chunks": state.index.n, "terms": state.index.n_terms, "version": state.meta.get("dir")},
        )

    def reload(self) -> int:
        """Load the current on-disk index. On failure the previously loaded index keeps serving."""
        self.load()
        return self.size

    @property
    def loaded(self) -> bool:
        return self._state is not None

    @property
    def size(self) -> int:
        return 0 if self._state is None else self._state.index.n

    @property
    def meta(self) -> Dict[str, Any]:
        return {} if self._state is None else dict(self._state.meta)

    # ---------------------------------------------------------------- retrieval
    def _select(self, state: _State, query: str, k: int, fetch_k: int) -> List[tuple]:
        """Best rows with at most ``max_chunks_per_doc`` per document, until ``k`` are found.

        ``fetch_k`` is the initial candidate pool; it grows when the per-document cap filtered too much,
        so a query dominated by one long report still returns ``k`` results from other documents.
        """
        scores = state.index.score_all(query)
        n_pos = int(np.count_nonzero(scores > 0))
        cap, min_score = self.s.max_chunks_per_doc, self.s.min_score
        pool = min(max(fetch_k, k), n_pos)
        while True:
            ids, top = BM25Index.rank_scores(scores, pool)
            chosen: List[tuple] = []
            per_doc: Dict[int, int] = {}
            for idx, score in zip(ids.tolist(), top.tolist()):
                if score < min_score:
                    break  # ranked best-first, nothing later can pass
                code = int(state.docmap[idx])
                if cap and per_doc.get(code, 0) >= cap:
                    continue
                per_doc[code] = per_doc.get(code, 0) + 1
                chosen.append((idx, score))
                if len(chosen) >= k:
                    return chosen
            if pool >= n_pos:
                return chosen
            pool = min(pool * 4, n_pos)

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        use_mmr: Optional[bool] = None,
        fetch_k: Optional[int] = None,
        mmr_lambda: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        if self._state is None:
            self.load()
        state = self._state
        assert state is not None

        k = k or self.s.top_k
        chosen = self._select(state, query, k, fetch_k or self.s.fetch_k)
        rows = state.store.get_many([idx for idx, _ in chosen])
        output: List[RetrievedChunk] = []
        for idx, score in chosen:
            row = rows.get(idx)
            if row is None:  # cannot happen with a consistent index; never cite something we cannot show
                log.error("chunk_row_missing", extra={"row": idx})
                continue
            page = row.get("page")
            output.append(
                RetrievedChunk(
                    chunk_id=str(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    title=str(row.get("title") or ""),
                    url=str(row.get("url") or ""),
                    date_published=row.get("date_published") or None,
                    category=row.get("category") or None,
                    source_type=str(row.get("source_type") or ""),
                    page=None if page is None else int(page),
                    text=str(row["text"]),
                    score=float(score),
                )
            )
        return output
