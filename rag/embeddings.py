"""Embedding backends. `sentence-transformers` for real use, `hash` for offline tests/CI."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import List, Protocol

import numpy as np

from common.config import Settings

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    dim: int

    def encode_documents(self, texts: List[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype("float32")


class HashEmbedder:
    """Deterministic signed bag-of-words hashing. Not semantic - but good enough to test plumbing."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return v

    def encode_documents(self, texts: List[str]) -> np.ndarray:
        return _l2(np.stack([self._vec(t) for t in texts]))

    def encode_query(self, text: str) -> np.ndarray:
        return _l2(self._vec(text)[None, :])[0]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.query_prefix = _BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""
        self.dim = int(self.model.get_sentence_embedding_dimension() or 0)

    def encode_documents(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(emb, dtype="float32")

    def encode_query(self, text: str) -> np.ndarray:
        emb = self.model.encode(
            [self.query_prefix + text], normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(emb[0], dtype="float32")


@lru_cache(maxsize=4)
def _cached(backend: str, model: str, batch: int) -> Embedder:
    if backend == "hash":
        return HashEmbedder()
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model, batch)
    raise ValueError(f"unknown EMBEDDING_BACKEND={backend!r}")


def get_embedder(settings: Settings) -> Embedder:
    return _cached(settings.embedding_backend, settings.embedding_model, settings.embedding_batch_size)
