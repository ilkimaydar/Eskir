"""Exact search structures shared by the methods: a vector matrix, BM25, rank fusion."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .schema import Memory
from .text import words


class BM25:
    """Okapi BM25 with k1 = 1.5, b = 0.75 and the idf log(1 + (N - df + 0.5) / (df + 0.5))."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.n = len(docs)
        self.post: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        tmp: dict[str, list[tuple[int, int]]] = {}
        dl = np.zeros(self.n)
        for i, d in enumerate(docs):
            tf: dict[str, int] = {}
            for w in words(d):
                tf[w] = tf.get(w, 0) + 1
            dl[i] = sum(tf.values())
            for w, c in tf.items():
                tmp.setdefault(w, []).append((i, c))
        norm = k1 * (1 - b + b * dl / max(dl.mean() if self.n else 1.0, 1e-9))
        for w, lst in tmp.items():
            ids = np.array([i for i, _ in lst], np.int64)
            tf_ = np.array([c for _, c in lst], float)
            idf = np.log(1 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            self.post[w] = (ids, idf * tf_ * (k1 + 1) / (tf_ + norm[ids]))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n)
        for w in words(query):
            if w in self.post:
                ids, v = self.post[w]
                s[ids] += v
        return s


def top(scores: np.ndarray, k: int, allow: np.ndarray | None = None, positive: bool = False) -> np.ndarray:
    """Rows of the k highest scores among `allow`, best first; ties go to the later row (the newer memory)."""
    rows = np.arange(len(scores)) if allow is None else np.flatnonzero(allow)
    if positive:
        rows = rows[scores[rows] > 0]
    if len(rows) == 0 or k <= 0:
        return np.zeros(0, np.int64)
    order = np.lexsort((-rows, -scores[rows]))
    return rows[order[:k]]


def rrf(lists: Sequence[Sequence[int]], const: float = 60.0) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: sum over the lists of 1 / (const + rank), rank starting at 1; ties: newer first."""
    s: dict[int, float] = {}
    for lst in lists:
        for r, i in enumerate(lst, 1):
            s[int(i)] = s.get(int(i), 0.0) + 1.0 / (const + r)
    return sorted(s.items(), key=lambda kv: (-kv[1], -kv[0]))


class Index:
    """Memories in insertion order with their vectors, times and a lazily built BM25."""

    def __init__(self, items: list[Memory], embed, keys: list[str] | None = None) -> None:
        """`keys`: the texts that are searched, if they differ from the texts that are shown."""
        self.items = items
        self.keys = keys if keys is not None else [m.text for m in items]
        self.X = embed(self.keys) if items else np.zeros((0, embed.dim), np.float32)
        self.said = np.array([m.said_at.timestamp() for m in items], float)
        self._bm: BM25 | None = None

    @property
    def bm(self) -> BM25:
        if self._bm is None:
            self._bm = BM25(self.keys)
        return self._bm

    def __len__(self) -> int:
        return len(self.items)
