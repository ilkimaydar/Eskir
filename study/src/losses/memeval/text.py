"""Text helpers without external data: words for BM25, a neutral token count, sentence split, segments."""
from __future__ import annotations

import math
import re

_W = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = frozenset("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just let me more most my myself no nor not now of off
on once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which while
who whom why will with would you your yours yourself yourselves i'm i've i'd i'll it's that's there's don't didn't
doesn't isn't wasn't can't you're we're they're he's she's what's let's""".split())


def stem(w: str) -> str:
    """Harman's S stemmer: ies -> y, es -> e, s -> nothing, each with its published exceptions."""
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("ies") and not w.endswith(("eies", "aies")):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and not w.endswith(("aes", "ees", "oes")):
        return w[:-1]
    if len(w) > 2 and w.endswith("s") and not w.endswith(("us", "ss")):
        return w[:-1]
    return w


def words(s: str) -> list[str]:
    """Lower-case stems without stop words (terms of BM25 and of the lexical checks)."""
    return [stem(w) for w in _W.findall(s.lower().replace("\u2019", "'")) if w not in STOP]


_PIECE = re.compile(r"[A-Za-z]{1,7}|\d{1,3}|[^\sA-Za-z\d]")


def count_tokens(s: str) -> int:
    """Neutral token count used for every budget: letter runs cut at 7, digit runs cut at 3, one per other sign.

    It does not depend on the answering model, so two models receive byte-identical contexts. The true token
    counts of the models are logged beside it."""
    return len(_PIECE.findall(s))


_SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")


def sentences(s: str) -> list[str]:
    return [x.strip() for x in _SENT.split(s) if x and x.strip()]


def segments(text: str, max_tokens: int) -> list[str]:
    """Cut a long text into pieces of at most `max_tokens` at sentence ends (words if one sentence is longer)."""
    if count_tokens(text) <= max_tokens:
        return [text]
    out: list[str] = []
    cur: list[str] = []
    size = 0
    for s in sentences(text):
        n = count_tokens(s)
        if n > max_tokens:
            if cur:
                out.append(" ".join(cur))
                cur, size = [], 0
            ws = s.split()
            step = max(1, math.floor(len(ws) * max_tokens / n))
            out += [" ".join(ws[a:a + step]) for a in range(0, len(ws), step)]
            continue
        if size + n > max_tokens and cur:
            out.append(" ".join(cur))
            cur, size = [], 0
        cur.append(s)
        size += n
    if cur:
        out.append(" ".join(cur))
    return out
