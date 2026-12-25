"""The choice of a design, as in the manuscript: four counted error rates times four losses of the model that reads the notes.

Losses of the reader (class Reader, all as shares of right answers):
    b    an outdated note stands beside the current one (question about the present)
    c    the older note is missing (question about the past)
    c1   the current note is missing (question about the present)
    c0   the needed note is missing (any other question)
Rates of a design (class Rates), counted on labelled questions:
    p1   all outdated notes are hidden and nothing needed is lost (present)
    p2   a needed note is hidden (present)       p3   the same (past)       p4   the same (other questions)"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .waiting import Costs, Rates, gains, mix, needs_older

SHOW_ALL = "show all"


@dataclass(frozen=True)
class Choice:
    design: str
    gain: float
    gains: dict[str, float]


def _shares(**v: float) -> None:
    """a share is written as 0.20; 20 would give a wrong number without a word"""
    bad = {k: x for k, x in v.items() if not 0 <= x <= 1}
    if bad:
        raise ValueError(f"{', '.join(f'{k} = {x}' for k, x in bad.items())}: a share lies between 0 and 1, write 20 percent as 0.20")


def threshold(reader: Costs) -> float:
    """b / (b + c): hiding an old note pays if fewer than this share of the questions need it. 0 if outdated notes cost nothing (b not above 0): then never hide"""
    _shares(b=abs(reader.b), c=abs(reader.c))                            # a measured loss can fall a little below 0 by chance
    return reader.b / (reader.b + max(reader.c, 0.0)) if reader.b > 0 else 0.0


def may_close(still_holds: float, reader: Costs, past: float = 0.0) -> bool:
    """May a memory hide the old note as soon as the new one arrives? still_holds: how often an old fact of this kind still holds; past: share of questions about the past"""
    _shares(still_holds=still_holds, past=past)
    return needs_older(past, still_holds) < threshold(reader)


def may_mark(still_holds: float, reader: Costs) -> bool:
    """The same for a memory that keeps the note with a mark and applies the mark to questions about the present only: the mix of questions does not matter"""
    _shares(still_holds=still_holds)
    return still_holds < threshold(reader)


def foretell(rates: Rates, reader: Costs, past: float = 0.0, others: float = 0.0) -> float:
    """Expected change in accuracy per question about a changed fact, against showing all notes. past: share of questions about the past among them;
    others: number of other questions for each of them"""
    _shares(past=past, p1=rates.p1, p2=rates.p2, p3=rates.p3, p4=rates.p4)
    if others < 0:
        raise ValueError(f"others = {others}: the number of other questions for each question about a changed fact, 0 or more")
    return mix(gains(rates, reader), past, others)


def choose(designs: Mapping[str, Rates], reader: Costs, past: float = 0.0, others: float = 0.0) -> Choice:
    """The design with the largest expected gain; showing all notes counts as a gain of zero"""
    g = {name: foretell(r, reader, past, others) for name, r in designs.items()}
    best = max(g, key=lambda k: g[k]) if g else SHOW_ALL
    return Choice(best, g[best], g) if g and g[best] > 0 else Choice(SHOW_ALL, 0.0, g)


def count_rates(questions: Iterable[tuple[str, bool, bool]]) -> Rates:
    """Rates from labelled questions: (kind, are all outdated notes hidden?, is a needed note hidden?), kind is "now", "past" or "other" """
    n, hit = {"now": 0, "past": 0, "other": 0}, {"p1": 0, "now": 0, "past": 0, "other": 0}
    for kind, clean, lost in questions:
        n[kind] += 1
        hit[kind] += bool(lost)
        hit["p1"] += kind == "now" and bool(clean) and not lost
    share = lambda k, of: hit[k] / n[of] if n[of] else 0.0               # noqa: E731
    return Rates(share("p1", "now"), share("now", "now"), share("past", "past"), share("other", "other"))
