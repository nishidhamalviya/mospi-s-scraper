"""Lightweight BM25 keyword search without PyTorch, FAISS or ML models.

Memory layout (why this file exists in its current form)
--------------------------------------------------------
The first BM25 version stored every tokenised chunk in ``bm25.json`` and, on load, re-tokenised all of it
into one Python ``Counter`` per chunk. For 19,674 chunks that is ~3.8 million dict entries and pushed the
API process to ~1 GB RSS - twice Render's 512 MB limit.

This version keeps the *same tokenizer and the same scoring formula* but stores an inverted index as three
flat NumPy arrays (CSR layout, one row per term):

* ``offsets[t] .. offsets[t+1]`` - slice of the postings that belong to term ``t``
* ``doc_ids``                   - chunk row numbers (uint32)
* ``weights``                   - the precomputed BM25 contribution of (term, chunk) incl. IDF (float32)

plus the vocabulary (``vocab.txt``, one term per line, line number = term id). Scoring a query is a
handful of vectorised scatter-adds into a float64 array of length N. ~4 M postings cost ~31 MB.
"""

from __future__ import annotations

import math
import re
from array import array
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")

POSTINGS_FILE = "postings.npz"
VOCAB_FILE = "vocab.txt"


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


def _u32(buf: array) -> np.ndarray:
    if buf.itemsize != 4:  # pragma: no cover - 'I' is 4 bytes on every supported platform
        return np.asarray(buf, dtype=np.uint32)
    return np.frombuffer(buf, dtype=np.uint32)


class BM25Index:
    """Okapi BM25 with ``idf = ln(1 + (N - df + 0.5) / (df + 0.5))`` (k1=1.5, b=0.75 by default)."""

    def __init__(
        self,
        documents: Optional[List[str]] = None,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        _arrays: Optional[Dict[str, Any]] = None,
        _vocab: Optional[Dict[str, int]] = None,
    ):
        if _arrays is None:  # backwards-compatible constructor: BM25Index(list_of_texts)
            built = BM25Index.build(documents or [], k1=k1, b=b)
            _arrays, _vocab = built._arrays_dict(), built.vocab
        assert _vocab is not None
        self.k1 = float(_arrays["k1"])
        self.b = float(_arrays["b"])
        self.n = int(_arrays["n"])
        self.offsets: np.ndarray = _arrays["offsets"]
        self.doc_ids: np.ndarray = _arrays["doc_ids"]
        self.weights: np.ndarray = _arrays["weights"]
        self.vocab: Dict[str, int] = _vocab

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, texts: Iterable[str], k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        """Single streaming pass over ``texts``; peak memory is a few compact arrays, not N Counters."""
        vocab: Dict[str, int] = {}
        term_buf, doc_buf, tf_buf, len_buf = array("I"), array("I"), array("I"), array("I")
        for doc, text in enumerate(texts):
            tokens = tokenize(text)
            len_buf.append(len(tokens))
            for term, tf in Counter(tokens).items():
                tid = vocab.get(term)
                if tid is None:
                    tid = vocab[term] = len(vocab)
                term_buf.append(tid)
                doc_buf.append(doc)
                tf_buf.append(tf)

        n = len(len_buf)
        terms, docs, tfs = _u32(term_buf), _u32(doc_buf), _u32(tf_buf)
        df_counts = np.bincount(terms, minlength=len(vocab))
        offsets = np.zeros(len(vocab) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(df_counts)

        lengths = _u32(len_buf).astype(np.float64)
        avg = float(lengths.sum()) / max(n, 1)
        df = df_counts.astype(np.float64)
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        norm = k1 * (1.0 - b + b * lengths / max(avg, 1.0))
        del df, df_counts, lengths

        # BM25 weight per posting, computed in float64 blocks to keep temporaries small
        weights = np.empty(terms.shape[0], dtype=np.float32)
        block = 1 << 18
        for lo in range(0, terms.shape[0], block):
            hi = lo + block
            tf_blk = tfs[lo:hi].astype(np.float64)
            weights[lo:hi] = idf[terms[lo:hi]] * tf_blk * (k1 + 1.0) / (tf_blk + norm[docs[lo:hi]])
        del tfs, tf_buf, idf, norm

        order = np.argsort(terms, kind="stable")  # group by term; doc ids stay ascending inside a term
        del terms, term_buf
        doc_ids = docs[order]
        del docs, doc_buf
        weights = weights[order]
        del order

        arrays: Dict[str, Any] = {
            "offsets": offsets,
            "doc_ids": doc_ids,
            "weights": weights,
            "n": np.int64(n),
            "k1": np.float64(k1),
            "b": np.float64(b),
        }
        return cls(_arrays=arrays, _vocab=vocab)

    def _arrays_dict(self) -> Dict[str, Any]:
        return {
            "offsets": self.offsets,
            "doc_ids": self.doc_ids,
            "weights": self.weights,
            "n": np.int64(self.n),
            "k1": np.float64(self.k1),
            "b": np.float64(self.b),
        }

    # ----------------------------------------------------------------- query
    @property
    def n_terms(self) -> int:
        return len(self.vocab)

    @property
    def n_postings(self) -> int:
        return int(self.doc_ids.shape[0])

    def score_all(self, query: str) -> np.ndarray:
        """BM25 score of every chunk (float64, length N). Repeated query terms count repeatedly."""
        scores = np.zeros(self.n, dtype=np.float64)
        for term, qtf in Counter(tokenize(query)).items():
            tid = self.vocab.get(term)
            if tid is None:
                continue
            lo, hi = int(self.offsets[tid]), int(self.offsets[tid + 1])
            # doc ids are unique within one term, so fancy-index += is a correct scatter-add
            scores[self.doc_ids[lo:hi]] += qtf * self.weights[lo:hi].astype(np.float64)
        return scores

    @staticmethod
    def rank_scores(scores: np.ndarray, limit: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Positive-scoring rows, best first; ties broken by lower row number (deterministic)."""
        pos = np.flatnonzero(scores > 0)
        if pos.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        if limit is not None and 0 < limit < pos.size:
            vals = scores[pos]
            kth = np.partition(vals, pos.size - limit)[pos.size - limit]
            pos = pos[vals >= kth]  # keeps boundary ties so the cut below is exact
        order = pos[np.lexsort((pos, -scores[pos]))]
        if limit is not None and limit > 0:
            order = order[:limit]
        return order.astype(np.int64), scores[order].astype(np.float32)

    def search(self, query: str, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Top-``k`` positive-scoring rows -> (ids int64, scores float32). Same contract as before."""
        if k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        return self.rank_scores(self.score_all(query), k)

    # ------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / POSTINGS_FILE, **self._arrays_dict())
        terms = [""] * len(self.vocab)
        for term, tid in self.vocab.items():
            terms[tid] = term
        (directory / VOCAB_FILE).write_text("\n".join(terms), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        """Reads the arrays fully into RAM (no mmap), so index files are never held open - this keeps
        hot-swapping/deleting index directories safe on Windows too."""
        with np.load(directory / POSTINGS_FILE, allow_pickle=False) as data:
            arrays: Dict[str, Any] = {key: data[key] for key in data.files}
        text = (directory / VOCAB_FILE).read_text(encoding="utf-8")
        vocab = {term: i for i, term in enumerate(text.split("\n"))} if text else {}
        del text
        expected = int(arrays["offsets"].shape[0]) - 1
        if len(vocab) != expected:
            raise ValueError(f"vocabulary has {len(vocab)} terms but postings expect {expected}")
        return cls(_arrays=arrays, _vocab=vocab)


def idf(n: int, df: int) -> float:
    """Exposed for tests/documentation: the IDF used above."""
    return math.log(1 + (n - df + 0.5) / (df + 0.5))
