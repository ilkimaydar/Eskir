"""A limit on the share of questions that lose needed evidence.

A statement is hidden if its score is strictly above a threshold. The critical score of a question is the smallest
threshold at which nothing needed that the unfiltered context shows is hidden: for each needed statement the lowest score
among the candidates that show it, then the largest of these values. The threshold is a conformal quantile of the critical
scores of calibration questions, so that P(critical score > threshold) <= alpha for an exchangeable new question.
The context builder keeps every visible statement of the unfiltered context and only fills the room that hiding made.
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

import numpy as np


def critical_score(needed: Sequence[Sequence[int]], scores: np.ndarray, shown: Iterable[int]) -> float | None:
    """`needed`: for every needed statement the candidate positions that show it. None if none of them is shown."""
    vis = set(shown)
    z = [min(float(scores[i]) if i < len(scores) else -math.inf for i in g if i in vis) for g in needed if vis & set(g)]
    return max(z) if z else None


def threshold(critical: Sequence[float], alpha: float, confidence: float | None = None) -> float:
    """Hide a statement if its score is strictly above the returned value (inf: hide nothing). Without `confidence` the limit
    holds on average over calibration sets; with it, with that probability for the calibration set at hand (binomial rule)."""
    n = len(critical)
    m = math.floor(alpha * (n + 1) + 1e-9) - 1                     # so many calibration questions may lose evidence
    if confidence is not None:
        m, tail = -1, (1 - alpha) ** n                             # tail = P(Binomial(n, alpha) <= m + 1)
        while tail <= 1 - confidence and m + 1 < n:
            m += 1
            tail += math.comb(n, m + 1) * alpha ** (m + 1) * (1 - alpha) ** (n - m - 1)
    if m < 0:
        return math.inf
    if m >= n:
        return -math.inf
    return float(sorted(critical, reverse=True)[m])


def folds(ids: Iterable[str], n: int = 5, seed: str = "20261223") -> dict[str, int]:
    """Fold of every cluster (dialogue, person), balanced, in an order that does not depend on the file."""
    o = sorted(set(ids), key=lambda x: hashlib.sha256((seed + "fold" + x).encode()).hexdigest())
    return {x: i % n for i, x in enumerate(o)}


def cross_thresholds(critical: Mapping[str, float | None], fold: Mapping[str, int], alpha: float, confidence: float | None = None) -> dict[int, float]:
    """Threshold for every fold from the questions of the other folds (questions without shown evidence do not count)."""
    out = {}
    for f in sorted(set(fold.values())):
        out[f] = threshold([z for q, z in critical.items() if z is not None and fold[q] != f], alpha, confidence)
    return out


def loss_allowed(alpha: float, n: int, z: float = 1.645) -> float:
    """Largest measured share that still agrees with a true share of alpha (one-sided 95 percent, normal form)."""
    return alpha + z * math.sqrt(alpha * (1 - alpha) / max(n, 1))
