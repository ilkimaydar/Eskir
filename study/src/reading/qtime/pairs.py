"""Which pairs (older statement, newer statement) are tested.

When asked: only among the K best candidates of one question; every older candidate meets at most `partners` newer ones.
On arrival: every statement is compared, when it is stored, with its `near` most similar earlier statements, so a stored
statement meets `near` later ones on average. The same number on both sides gives both moments the same number of tests.
Every pair carries its rank (1 = closest), so that the results for fewer tests can be read off a run with more.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def question_pairs(X: np.ndarray, q: np.ndarray, said: np.ndarray, depth: int, partners: int = 3) -> list[tuple[int, int, int]]:
    """Triples (older position, newer position, rank of the newer one for the older). X: unit vectors of the candidates, best first; q: vector of the question;
    said: times. The first `depth` candidates are tested. Partners of an older one are the later statements that are
    closest both to it and to the question: highest min(q.o, q.n) * (o.n)."""
    sim_q = X @ q
    out: list[tuple[int, int, int]] = []
    for i in range(min(depth, len(X))):
        later = np.flatnonzero(said > said[i])
        if len(later) == 0:
            continue
        v = np.minimum(sim_q[i], sim_q[later]) * (X[later] @ X[i])
        for k, j in enumerate(later[np.lexsort((later, -v))[:partners]], 1):
            out.append((i, int(j), k))
    return out


def write_tests(X: np.ndarray, said: np.ndarray, wanted: np.ndarray, near: int = 10) -> dict[int, list[tuple[int, int]]]:
    """For every row in `wanted`: the later rows whose list of `near` most similar earlier rows contains it, each with the
    place in that list (1 = most similar).

    This is what a store that closes facts on arrival would have tested. Rows must be in order of time."""
    if np.any(np.diff(said) < 0):
        raise ValueError("rows must be in order of time")
    want = set(int(i) for i in wanted)
    out: dict[int, list[tuple[int, int]]] = defaultdict(list)
    first_same = np.searchsorted(said, said, side="left")          # rows before this index were said strictly earlier
    for a in range(0, len(X), 512):
        S = X[a:a + 512] @ X.T
        for r, s in enumerate(S):
            j, m = a + r, int(first_same[a + r])
            if m == 0:
                continue
            row = s[:m]
            best = np.argpartition(-row, near - 1)[:near] if m > near else np.arange(m)
            for k, i in enumerate(best[np.lexsort((best, -row[best]))], 1):
                if int(i) in want:
                    out[int(i)].append((j, k))
    return dict(out)


def history_pairs(said: np.ndarray, near: int = 10) -> int:
    """Number of pair tests a store makes while it reads the whole history (for the cost table)."""
    earlier = np.searchsorted(said, said, side="left")
    return int(np.minimum(earlier, near).sum())
