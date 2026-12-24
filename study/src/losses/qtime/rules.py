"""Scores of an older statement without a language model.

With the question: the sentences of both statements that are closest to the question must be similar and differ in a
number or a name. Without it: the most similar pair of sentences, with the same condition on numbers and names.
`keeps_all` is a list of words that mark questions about the past, a change, a sum or an order; it can be put on top of
either test.
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

_NUM = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
_NUM.update({"once": "1", "twice": "2", "thirty": "30", "forty": "40", "fifty": "50", "first": "1", "second": "2",
             "third": "3", "fourth": "4", "fifth": "5", "sixth": "6"})
_NOT_NAME = {"I", "I'm", "I've", "I'll", "I'd"}
KEEPS_ALL = re.compile(
    r"\b(previous|previously|before|initial|initially|original|originally|first|earlier|used to|former|formerly|"
    r"at the (?:start|beginning)|when i (?:just )?(?:started|got|began)|back when|prior|increase|decrease|"
    r"more (?:or|than|frequently)|less|compared?|difference|change[ds]?|switch(?:ed)?|both|order|earliest|in total|total|"
    r"altogether|all (?:of )?(?:the|my)|list|combined|overall|sum|average|how many (?:days|weeks|months|years|hours))\b",
    re.I)


def sentences(text: str, most: int = 14) -> list[str]:
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if len(x.split()) >= 3]
    return (s or [text.strip()])[:most]


def values(sentence: str) -> tuple[frozenset[str], frozenset[str]]:
    """Numbers (words or digits) and capitalised names of a sentence."""
    num = {m.replace(",", "") for m in re.findall(r"\d[\d,]*(?:[.:]\d+)?", sentence)}
    num |= {_NUM[w] for w in re.findall(r"[a-z]+", sentence.lower()) if w in _NUM}
    w = re.findall(r"[A-Za-z][\w'\-]*", sentence)
    return frozenset(num), frozenset(x for i, x in enumerate(w) if i and x[0].isupper() and x not in _NOT_NAME)


def differ(a: str, b: str) -> bool:
    (n1, c1), (n2, c2) = values(a), values(b)
    return n1 != n2 or c1 != c2


def keeps_all(question: str) -> bool:
    return bool(KEEPS_ALL.search(question))


def rule_scores(q: np.ndarray, sents: Sequence[Sequence[str]], vecs: Sequence[np.ndarray], said: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """(with the question, without it) for the first `depth` candidates; 0 means "no reason to hide"."""
    n = len(sents)
    best = [int(np.argmax(v @ q)) for v in vecs]
    B = np.stack([v[b] for v, b in zip(vecs, best)]) if n else np.zeros((0, 1))
    sq, ss = B @ q, B @ B.T
    ask, no = np.zeros(depth), np.zeros(depth)
    for i in range(min(depth, n)):
        for j in np.flatnonzero(said > said[i]):
            if differ(sents[i][best[i]], sents[j][best[j]]):
                ask[i] = max(ask[i], min(sq[i], sq[j]) * ss[i, j])
            M = vecs[i] @ vecs[j].T
            a, b = np.unravel_index(int(np.argmax(M)), M.shape)
            if M[a, b] > no[i] and differ(sents[i][a], sents[j][b]):
                no[i] = float(M[a, b])
    return ask, no
