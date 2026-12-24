"""Data types of temporal grounding (TG-Q question side, TG-M memory side); experiments E11-E13, paper v03 section V.

Time model
- The grid is the proleptic Gregorian DAY (``datetime.date.toordinal()``). An interval is half-open ``[start, end)``
  in day ordinals at a granularity (day, week, weekend, month, season, year, decade, range, open).
- Open bounds use the sentinels ``NEG_INF`` and ``POS_INF`` (BEFORE / AFTER predicates).
- Reference times (question time tau_q, session time tau_s) are dates; minute precision is not used by grounding.

Invariants
- ``Interval.start < Interval.end`` for every constructed interval (``__post_init__`` raises otherwise).
- Predicate types are the closed set ``PTYPES``; ``NONE`` means "no temporal constraint" (no window).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

NEG_INF = -1_000_000
POS_INF = 10_000_000

PTYPES: tuple[str, ...] = ("NONE", "AT", "IN", "BEFORE", "AFTER", "BETWEEN", "LAST_N", "ORDINAL")
GRANS: tuple[str, ...] = ("day", "week", "weekend", "month", "season", "year", "decade", "range", "open")
KINDS: tuple[str, ...] = ("DATE", "RANGE", "DURATION", "SET", "RELATIVE")
SOURCES: tuple[str, ...] = ("R0", "R1", "R2", "R3")
GRAN_RANK: dict[str, int] = {g: i for i, g in enumerate(GRANS)}


@dataclass(frozen=True)
class Interval:
    """Half-open day interval ``[start, end)`` at a granularity.

    Parameters
    ----------
    start, end : int
        Day ordinals (``date.toordinal()``) or the sentinels ``NEG_INF`` / ``POS_INF``.
    gran : str
        One of ``GRANS``.

    Raises
    ------
    ValueError
        If ``start >= end`` or the granularity is unknown.

    Example
    -------
    >>> Interval.from_dates(dt.date(2023, 5, 7), dt.date(2023, 5, 8), "day").days()
    1
    """

    start: int
    end: int
    gran: str

    def __post_init__(self) -> None:
        if self.start >= self.end:
            raise ValueError(f"empty interval [{self.start}, {self.end})")
        if self.gran not in GRANS:
            raise ValueError(f"unknown granularity {self.gran}")

    @staticmethod
    def from_dates(a: dt.date, b: dt.date, gran: str) -> Interval:
        """Interval ``[a, b)`` from two dates (``b`` exclusive)."""
        return Interval(a.toordinal(), b.toordinal(), gran)

    @property
    def open_start(self) -> bool:
        return self.start <= NEG_INF

    @property
    def open_end(self) -> bool:
        return self.end >= POS_INF

    def days(self) -> int:
        """Number of grid days (``end - start``; large for open intervals)."""
        return self.end - self.start

    def clip(self, lo: int, hi: int) -> tuple[int, int]:
        """``[max(start, lo), min(end, hi))`` as a pair (may be empty: a >= b)."""
        return max(self.start, lo), min(self.end, hi)

    def contains_day(self, d: int) -> bool:
        """True if day ordinal ``d`` lies in ``[start, end)``."""
        return self.start <= d < self.end

    def overlaps(self, other: Interval) -> bool:
        """True if the two half-open intervals share at least one day."""
        return self.start < other.end and other.start < self.end

    def widen(self, slack_days: int) -> Interval:
        """The interval widened by ``slack_days`` on both finite sides."""
        a = self.start if self.open_start else self.start - slack_days
        b = self.end if self.open_end else self.end + slack_days
        return Interval(a, b, self.gran)

    def midpoint(self) -> float:
        """Midpoint in day ordinals (finite intervals only)."""
        return (self.start + self.end) / 2.0

    def iso(self) -> str:
        """Readable form ``[YYYY-MM-DD, YYYY-MM-DD) gran``."""

        def f(x: int) -> str:
            if x <= NEG_INF:
                return "-inf"
            if x >= POS_INF:
                return "+inf"
            return dt.date.fromordinal(x).isoformat()

        return f"[{f(self.start)}, {f(self.end)}) {self.gran}"

    def to_json(self) -> list[int | str]:
        return [self.start, self.end, self.gran]

    @staticmethod
    def from_json(v: list[int | str] | None) -> Interval | None:
        if v is None:
            return None
        return Interval(int(v[0]), int(v[1]), str(v[2]))


@dataclass(frozen=True)
class Parsed:
    """Output of the deterministic normaliser for one expression.

    Attributes
    ----------
    interval : Interval or None
        The window (None only for ORDINAL).
    ptype : str
        Predicate type implied by the expression and its preposition (``PTYPES`` without NONE).
    kind : str
        Span kind (``KINDS``) used by the CRF label space.
    rule : str
        Name of the normaliser rule that fired (diagnostics, error analysis by expression type).
    """

    interval: Interval | None
    ptype: str
    kind: str
    rule: str


@dataclass(frozen=True)
class Candidate:
    """One candidate temporal expression proposed by a generator (R0-R3) or a learned tagger (M1, M3).

    Attributes
    ----------
    source : str
        Generator id (R0, R1, R2, R3, M1, M3).
    text : str
        The span text as normalised (preposition context included).
    char_start, char_end : int
        Character offsets of the span in the input text.
    parsed : Parsed or None
        Normaliser output (None if the span could not be normalised).
    native : str
        The generator's own resolution (string; features only, never used as a window).
    """

    source: str
    text: str
    char_start: int
    char_end: int
    parsed: Parsed | None
    native: str = ""


@dataclass
class Prediction:
    """TG-Q or TG-M output of one method for one item.

    Attributes
    ----------
    ptype : str
        ``PTYPES`` member; ``NONE`` means no filter / default interval.
    interval : Interval or None
        The window (TG-Q) or valid-time interval (TG-M).
    confidence : float
        Score in [0, 1] (rules: agreement-based; learned: model probability).
    span : str
        Chosen span text ("" for NONE).
    sources : tuple of str
        Generators that proposed the chosen window.
    """

    ptype: str
    interval: Interval | None
    confidence: float = 1.0
    span: str = ""
    sources: tuple[str, ...] = field(default_factory=tuple)

    def to_json(self) -> dict[str, object]:
        return {
            "ptype": self.ptype,
            "interval": None if self.interval is None else self.interval.to_json(),
            "confidence": round(float(self.confidence), 6),
            "span": self.span,
            "sources": list(self.sources),
        }


NONE_PRED = Prediction("NONE", None, 1.0, "", ())
