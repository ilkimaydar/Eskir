"""Memory units made from sessions: turn segments (no language model) and extracted facts (shared cache)."""
from __future__ import annotations

import datetime as dt
from typing import Any, Callable, Iterable

from .schema import Memory, Session
from .text import segments

GENERIC = ("user", "assistant")


def turn_units(sessions: Iterable[Session], max_tokens: int = 200, speakers: tuple[str, ...] | None = None) -> list[Memory]:
    """One memory per turn; a long turn is cut into segments at sentence ends. Every method gets the same units.

    Named speakers are part of the text ("Caroline: ..."), because questions name them."""
    out: list[Memory] = []
    for s in sessions:
        for t in s.turns:
            if speakers and t.speaker not in speakers:
                continue
            for j, seg in enumerate(segments(t.text.strip(), max_tokens)):
                if not seg:
                    continue
                txt = seg if t.speaker.lower() in GENERIC else f"{t.speaker}: {seg}"
                out.append(Memory(f"{t.tid}/{j}", txt, s.when, t.speaker, (t.tid,), valid_from=s.when))
    return out


def as_date(x: Any, default: dt.datetime | None) -> dt.datetime | None:
    if isinstance(x, dt.datetime):
        return x
    if not x or not isinstance(x, str):
        return default
    s = x.strip().replace("/", "-").replace("Z", "")
    for n, f in ((19, "%Y-%m-%dT%H:%M:%S"), (16, "%Y-%m-%d %H:%M"), (10, "%Y-%m-%d"), (7, "%Y-%m"), (4, "%Y")):
        try:
            return dt.datetime.strptime(s[:n], f)
        except ValueError:
            continue
    return default


def fact_units(sessions: Iterable[Session], facts_of: Callable[[Session], list[dict[str, Any]]]) -> list[Memory]:
    """One memory per extracted fact. `facts_of(session)` returns dicts with subject, attribute, value, fact and
    optionally valid_from, valid_to and the index of the source turn. A missing start is the session time."""
    out: list[Memory] = []
    for s in sessions:
        for j, f in enumerate(facts_of(s)):
            txt = str(f.get("fact") or "").strip()
            if not txt:
                continue
            src = f.get("turn")
            idx = [i for i in (src if isinstance(src, list) else [src]) if isinstance(i, int) and 0 <= i < len(s.turns)]
            tids = tuple(s.turns[i].tid for i in idx)
            vf = as_date(f.get("valid_from"), s.when)
            vt = as_date(f.get("valid_to"), None)
            if vt is not None and vf is not None and vt <= vf:
                vt = None
            out.append(Memory(f"{s.sid}/f{j}", txt, s.when, str(f.get("subject", "")), tids, valid_from=vf,
                              valid_to=vt, fact={k: str(f.get(k, "") or "") for k in ("subject", "attribute", "value")}))
    return out
