"""Date range of a question by rules, without a language model and without extra packages.

ground/normalize.py and ground/schema.py are unchanged copies from the code of our earlier manuscript
(code_v3, freeze E1). There three libraries proposed the spans; here every run of up to 8 words is offered to the
same normaliser, the longest readable runs win, and a run inside a longer one is dropped."""
from __future__ import annotations

import datetime as dt
import re

from .ground.normalize import parse
from .ground.schema import NEG_INF, POS_INF

_TOK = re.compile(r"[A-Za-z0-9/'\u2019-]+(?:,(?=\s\d{4}))?")
_CUE = re.compile(r"\d|yesterday|today|tonight|ago|last|past|previous|this|next|week|month|year|day|spring|summer|fall|"
                  r"autumn|winter|before|after|since|until|january|february|march|april|may|june|july|august|september|"
                  r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|oct|nov|dec", re.I)
_BAD = frozenset({"may", "march", "mar", "sat", "sun", "second", "fall", "spring"})       # words with other meanings
_DURATION = re.compile(r"^(?:the )?(?:past|last) (?:time|one)$", re.I)


def spans(text: str, ref: dt.date) -> list[tuple[int, int, object]]:
    """Readable time expressions as (start, end, parsed), longest first choice, no overlaps, in text order."""
    toks = [(m.start(), m.end()) for m in _TOK.finditer(text)]
    found = []
    for i in range(len(toks)):
        for n in range(min(8, len(toks) - i), 0, -1):
            a, b = toks[i][0], toks[i + n - 1][1]
            s = text[a:b]
            if not _CUE.search(s) or (n == 1 and s.lower() in _BAD) or _DURATION.match(s):
                continue
            p = parse(s, ref, None, None)
            if p is not None and p.interval is not None:
                found.append((a, b, p))
                break                                     # the longest readable run that starts here
    found.sort(key=lambda t: (-(t[1] - t[0]), t[0]))
    keep: list[tuple[int, int, object]] = []
    for f in found:
        if all(f[1] <= g[0] or g[1] <= f[0] for g in keep):
            keep.append(f)
    return sorted(keep, key=lambda t: t[0])


def rule_window(question: str, asked_at: dt.datetime) -> tuple[dt.datetime, dt.datetime] | None:
    """The range of the longest time expression that does not lie in the future; None if there is none."""
    ref = asked_at.date()
    best = None
    for a, b, p in spans(question, ref):
        iv = p.interval                                   # type: ignore[attr-defined]
        if iv.start > ref.toordinal():
            continue
        if best is None or (b - a, -iv.days()) > (best[0], -best[1].days()):
            best = (b - a, iv)
    if best is None:
        return None
    lo, hi = max(best[1].start, 1), min(best[1].end, dt.date.max.toordinal() - 3)
    lo = dt.date(1900, 1, 1).toordinal() if best[1].start <= NEG_INF else lo
    hi = ref.toordinal() + 1 if best[1].end >= POS_INF else hi
    if lo >= hi:
        return None
    mid = dt.time(0, 0)
    return dt.datetime.combine(dt.date.fromordinal(lo), mid), dt.datetime.combine(dt.date.fromordinal(hi), mid)
