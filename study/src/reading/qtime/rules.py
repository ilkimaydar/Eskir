"""Small text rules: sentences, numbers and names of a sentence. `keeps_all`, a list of words that mark questions about the
past, a change, a sum or an order, serves the stand-in judge of the tests only; no design of the study uses it."""
from __future__ import annotations

import re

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
