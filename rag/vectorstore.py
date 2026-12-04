"""Tiny vector index: FAISS (inner product on unit vectors = cosine) with a NumPy fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

faiss: Any
try:  # faiss-cpu is optional at import time so tests/CI can run without it
    import faiss  # type: ignore[no-redef]
except ImportError:  # pragma: no cover
    faiss = None


class VectorIndex:
    def __init__(self, vectors: np.ndarray, faiss_index: Optional[Any] = None):
        self.vectors = vectors
        self._faiss = faiss_index

    @property
    def size(self) -> int:
        return int(self.vectors.shape[0])

    @classmethod
    def build(cls, vectors: np.ndarray) -> "VectorIndex":
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        index = None
        if faiss is not None:
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
        return cls(vectors, index)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)  # also used for MMR + fallback
        if self._faiss is not None:
            faiss.write_index(self._faiss, str(directory / "index.faiss"))

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        vectors = np.load(directory / "vectors.npy")
        index = None
        if faiss is not None and (directory / "index.faiss").exists():
            index = faiss.read_index(str(directory / "index.faiss"))
        return cls(vectors, index)

    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        k = max(1, min(k, self.size))
        q = np.asarray(query, dtype="float32")
        if self._faiss is not None:
            scores, ids = self._faiss.search(q[None, :], k)
            keep = ids[0] >= 0
            return ids[0][keep], scores[0][keep]
        scores_all = self.vectors @ q
        top = np.argpartition(-scores_all, k - 1)[:k]
        top = top[np.argsort(-scores_all[top])]
        return top, scores_all[top]
