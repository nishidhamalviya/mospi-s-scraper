
"""Lightweight BM25 keyword search without PyTorch, FAISS or ML models."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.documents = [tokenize(doc) for doc in documents]
        self.k1 = k1
        self.b = b
        self.doc_lengths = [len(doc) for doc in self.documents]
        self.avg_length = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.term_freqs = [Counter(doc) for doc in self.documents]

        self.doc_freqs = Counter()
        for frequencies in self.term_freqs:
            self.doc_freqs.update(frequencies.keys())

        self.n = len(self.documents)

    def search(self, query: str, k: int) -> Tuple[np.ndarray, np.ndarray]:
        scores = []

        for i, frequencies in enumerate(self.term_freqs):
            score = 0.0
            for term in tokenize(query):
                tf = frequencies.get(term, 0)
                if not tf:
                    continue

                df = self.doc_freqs[term]
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                length = self.doc_lengths[i]
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * length / max(self.avg_length, 1)
                )
                score += idf * tf * (self.k1 + 1) / denominator

            scores.append(score)

        top = sorted(range(self.n), key=lambda i: scores[i], reverse=True)
        top = [i for i in top[:k] if scores[i] > 0]

        return (
            np.asarray(top, dtype="int64"),
            np.asarray([scores[i] for i in top], dtype="float32"),
        )

    def save(self, path: Path) -> None:
        data = {
            "documents": [" ".join(doc) for doc in self.documents],
            "k1": self.k1,
            "b": self.b,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["documents"], data["k1"], data["b"])
