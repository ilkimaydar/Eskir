"""Deterministic normaliser: temporal expression + reference time -> interval at a granularity (E11-E13, paper v03 V-A).

Every grounding method (rules R1-R4, CRF M1, selector M2, MiniLM tagger M3) passes its detected spans through
``parse``, so the methods differ only in DETECTION and SELECTION (EXPANSION_v1 section 2.2, pipeline step 3).
R0 (the Part II router) is the exception: it is kept byte-identical with its own windows.

Conventions (day grid, half-open; schema.py)
- Absolute: "8 May 2023" / "May 8, 2023" / "2023-05-08" -> that day; "May 2023" -> the month; "2022" -> the year;
  "early/mid/late May 2023" -> days 1-10 / 11-20 / 21-end; "the 1990s" -> the decade, "early 2000s" -> 2000-2003,
  "mid" -> +3..+6, "late" -> +6..+9; seasons are meteorological (spring Mar-May, summer Jun-Aug, fall Sep-Nov,
  winter Dec of the previous year - Feb).
- Day or month without a year: the occurrence closest to the reference date.
- Relative to the reference date D: yesterday = D-1; N days ago = D-N; last week = the week before D = [D-7, D);
  N weeks ago = [D-7N, D-7N+7); last weekend = the latest Sat-Sun ending on or before D; last <weekday> = the latest
  such day before D; N months / years ago = that calendar month / year; last / this / next month and year = calendar
  units; this week = the Monday-Sunday week of D; next week = [D+1, D+8).
- Anchored: "the week before X" = [X-7, X); "the weekend before X"; "the Friday before X"; "two weeks before X";
  "a few days before X" = [X-5, X-1) (few = 2..5 units); "the week of X" = the Monday-Sunday week of X.
- Prepositions: before X -> BEFORE [-inf, start(X)); until / by X -> BEFORE [-inf, end(X)); after X -> AFTER
  [end(X), +inf); since / starting X -> AFTER [start(X), +inf); between X and Y, from X to Y -> BETWEEN
  [start(X), end(Y)); as of X -> AT X; in / during / on X -> AT (day) or IN (coarser); the past / last N units ->
  LAST_N [D - N units, D + 1); "since we last talked" -> [previous session, D + 1).
- Tense: day-of-week and month names without a year resolve to the closest occurrence; bare weekdays prefer the past
  unless the text has a future cue (will, going to, plan, next, 'll, gonna, tomorrow).

Invariants
- ``parse`` is a pure function of (text, ref, prev); every returned interval has start < end.
- Ambiguous bare month names (may, march, abbreviations) are accepted only with a day, a year or a temporal
  preposition (avoids "I may go" -> May).
- Shifting ``ref`` by k days shifts every relative result by k days or less in the same direction (TG-M monotone;
  property test).

Complexity: O(len(text)) regex work per call (a few dozen anchored patterns).
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
from dataclasses import dataclass

from .schema import NEG_INF, POS_INF, Interval, Parsed

MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5,
    "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}  # fmt: skip
UNAMBIGUOUS_MONTHS = frozenset(
    {"january", "february", "april", "june", "july", "august", "september", "october", "november", "december"}
)
WEEKDAYS: dict[str, int] = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
}  # fmt: skip
NUMWORDS: dict[str, int] = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "a couple of": 2, "couple of": 2, "a couple": 2, "few": 3, "a few": 3, "several": 3,
}  # fmt: skip
FEW_WORDS = frozenset({"few", "a few", "several"})
SEASONS: dict[str, tuple[int, int]] = {"spring": (3, 6), "summer": (6, 9), "fall": (9, 12), "autumn": (9, 12)}
PART_OF_MONTH: dict[str, tuple[int, int | None]] = {
    "early": (1, 11), "beginning of": (1, 11), "the beginning of": (1, 11), "start of": (1, 11),
    "the start of": (1, 11), "mid": (11, 21), "middle of": (11, 21), "the middle of": (11, 21),
    "late": (21, None), "end of": (21, None), "the end of": (21, None),
}  # fmt: skip
ORDINALS: dict[str, int] = {
    "first": 1,
    "1": 1,
    "second": 2,
    "2": 2,
    "third": 3,
    "3": 3,
    "fourth": 4,
    "4": 4,
    "last": -1,
}

_M = "|".join(sorted(MONTHS, key=len, reverse=True))
_WD = "|".join(WEEKDAYS)
_NUM = r"(?:\d{1,3}|" + "|".join(sorted((re.escape(k) for k in NUMWORDS), key=len, reverse=True)) + ")"
_UNIT = r"(day|days|week|weeks|weekend|weekends|month|months|year|years)"
_FUTURE = re.compile(r"\b(will|going to|gonna|plan|plans|planning|planned|next|tomorrow|upcoming|soon)\b|'ll\b")
_HEDGE = re.compile(r"^(?:around|approximately|approx|about|roughly|nearly|almost|circa|sometime in|some time in)\s+")


@dataclass(frozen=True)
class Ref:
    """Reference context: the reference date (tau), the previous session date (or None) and the tense preference."""

    day: dt.date
    prev: dt.date | None = None
    future: bool = False


# ------------------------------------------------------------------------------------------------- calendar helpers
def month_bounds(y: int, m: int) -> tuple[dt.date, dt.date]:
    """First day of month ``m`` of year ``y`` and the first day of the next month."""
    a = dt.date(y, m, 1)
    b = dt.date(y + (m == 12), m % 12 + 1, 1)
    return a, b


def add_months(d: dt.date, n: int) -> dt.date:
    """``d`` moved by ``n`` calendar months (day clipped to the month length)."""
    y, m = divmod(d.month - 1 + n, 12)
    yy, mm = d.year + y, m + 1
    return dt.date(yy, mm, min(d.day, calendar.monthrange(yy, mm)[1]))


def week_monday(d: dt.date) -> dt.date:
    """Monday of the Monday-Sunday week containing ``d``."""
    return d - dt.timedelta(days=d.weekday())


def weekend_before(d: dt.date) -> dt.date:
    """Saturday of the latest Saturday-Sunday weekend that ends before ``d`` (Sunday + 1 <= d)."""
    s = d - dt.timedelta(days=(d.weekday() - 5) % 7)  # latest Saturday <= d
    if s + dt.timedelta(days=2) > d:
        s -= dt.timedelta(days=7)
    return s


def weekend_this(d: dt.date) -> dt.date:
    """Saturday of the weekend containing ``d`` (Sat/Sun) or the next one."""
    if d.weekday() == 5:
        return d
    if d.weekday() == 6:
        return d - dt.timedelta(days=1)
    return d + dt.timedelta(days=5 - d.weekday())


def weekday_before(d: dt.date, wd: int) -> dt.date:
    """Latest date strictly before ``d`` with weekday ``wd`` (0 = Monday)."""
    k = (d.weekday() - wd) % 7
    return d - dt.timedelta(days=k if k else 7)


def weekday_after(d: dt.date, wd: int) -> dt.date:
    """Earliest date strictly after ``d`` with weekday ``wd``."""
    k = (wd - d.weekday()) % 7
    return d + dt.timedelta(days=k if k else 7)


def _closest_year_day(month: int, day: int, ref: dt.date) -> dt.date | None:
    best: dt.date | None = None
    for y in (ref.year - 1, ref.year, ref.year + 1):
        try:
            c = dt.date(y, month, day)
        except ValueError:
            continue
        if best is None or abs((c - ref).days) < abs((best - ref).days):
            best = c
    return best


def _closest_month(month: int, ref: dt.date, future: bool) -> tuple[dt.date, dt.date]:
    cands = [month_bounds(y, month) for y in (ref.year - 1, ref.year, ref.year + 1)]
    for a, b in cands:
        if a <= ref < b:
            return a, b
    if future:
        fut = [c for c in cands if c[0] > ref]
        return min(fut, key=lambda c: (c[0] - ref).days)
    past = [c for c in cands if c[1] <= ref]
    return max(past, key=lambda c: c[0])


def _season(name: str, year: int) -> tuple[dt.date, dt.date]:
    if name == "winter":
        return dt.date(year - 1, 12, 1), dt.date(year, 3, 1)
    a, b = SEASONS[name]
    return dt.date(year, a, 1), dt.date(year, b, 1)


def _num(tok: str) -> int | None:
    tok = tok.strip()
    if tok.isdigit():
        v = int(tok)
        return v if 0 < v < 1000 else None
    return NUMWORDS.get(tok)


def _iv(a: dt.date, b: dt.date, gran: str) -> Interval | None:
    return Interval(a.toordinal(), b.toordinal(), gran) if a < b else None


def _ptype_for(iv: Interval) -> str:
    return "AT" if iv.gran == "day" else "IN"


# ------------------------------------------------------------------------------------------------------- cleaning
_ORD_SUFFIX = re.compile(r"\b(\d{1,2})(st|nd|rd|th)\b")
_GLUED = re.compile(r"(\d)([a-z])")
_GLUED2 = re.compile(r"([a-z])(\d)")


def clean(text: str) -> str:
    """Lower-case, ASCII quotes, digits split from letters ("3june" -> "3 june"), ordinal suffixes removed,
    punctuation (commas, periods, backticks) to spaces, whitespace collapsed."""
    t = text.lower()
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("–", "-"), ("—", "-")):
        t = t.replace(a, b)
    t = t.replace("`", " ")
    t = _ORD_SUFFIX.sub(r"\1", t)
    t = _GLUED.sub(r"\1 \2", t)
    t = _GLUED2.sub(r"\1 \2", t)
    t = re.sub(r"\b(\d{1,3}0) s\b", r"\1s", t)  # decades: "1970s" stays one token
    t = re.sub(r"\b([a-z]+) - (\d{3,4}0s)\b", r"\1 \2", t)
    t = _ORD_SUFFIX.sub(r"\1", t)
    t = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " - ", t)
    t = re.sub(r"[,;:!?()\"]", " ", t)
    t = re.sub(r"\.(?=\s|$)", " ", t)
    t = re.sub(r"(?<=[a-z])\.(?=\d)", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def future_cue(text: str) -> bool:
    """True if the text has a future-tense cue (used for bare weekdays and month names in memories)."""
    return bool(_FUTURE.search(text.lower()))


# ----------------------------------------------------------------------------------------------------- core parser
def _abs_core(t: str, r: Ref, ctx: bool) -> tuple[Interval, str] | None:
    """Absolute expressions (no relative unit). ``ctx`` = a temporal preposition or modifier preceded the core."""
    m = re.fullmatch(rf"(\d{{1,2}}) ({_M}) (\d{{4}})", t)
    if m:
        return _day(int(m[3]), MONTHS[m[2]], int(m[1]), "abs_dmy")
    m = re.fullmatch(rf"({_M}) (\d{{1,2}}) (\d{{4}})", t)
    if m:
        return _day(int(m[3]), MONTHS[m[1]], int(m[2]), "abs_mdy")
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t)
    if m:
        return _day(int(m[1]), int(m[2]), int(m[3]), "abs_iso")
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", t)
    if m:
        return _day(int(m[3]), int(m[1]), int(m[2]), "abs_us")
    m = re.fullmatch(rf"(\d{{1,2}}) ({_M})|({_M}) (\d{{1,2}})", t)
    if m:
        mon, d = (m[2], m[1]) if m[1] else (m[3], m[4])
        if mon in UNAMBIGUOUS_MONTHS or ctx or len(mon) > 3:
            day = _closest_year_day(MONTHS[mon], int(d), r.day)
            if day is not None:
                iv = _iv(day, day + dt.timedelta(days=1), "day")
                return (iv, "abs_dm_closest") if iv else None
        return None
    m = re.fullmatch(rf"(?:the )?(early|mid|late|beginning of|the beginning of|start of|the start of|middle of|"
                     rf"the middle of|end of|the end of)[ -]?({_M})(?: (\d{{4}}))?", t)  # fmt: skip
    if m:
        mon = MONTHS[m[2]]
        if m[3]:
            a, b = month_bounds(int(m[3]), mon)
        else:
            a, b = _closest_month(mon, r.day, r.future)
        lo, hi = PART_OF_MONTH[m[1]]
        a2 = a.replace(day=lo)
        b2 = b if hi is None else a.replace(day=hi)
        iv = _iv(a2, b2, "range")
        return (iv, "abs_part_month") if iv else None
    m = re.fullmatch(rf"({_M}) (\d{{4}})|({_M}) of (\d{{4}})", t)
    if m:
        mon, y = (m[1], m[2]) if m[1] else (m[3], m[4])
        a, b = month_bounds(int(y), MONTHS[mon])
        return Interval.from_dates(a, b, "month"), "abs_month_year"
    m = re.fullmatch(rf"(?:the month of )?({_M})", t)
    if m and (m[1] in UNAMBIGUOUS_MONTHS or ctx):
        a, b = _closest_month(MONTHS[m[1]], r.day, r.future)
        return Interval.from_dates(a, b, "month"), "abs_month_closest"
    m = re.fullmatch(r"(?:the year )?(1\d{3}|20\d{2})", t)
    if m:
        y = int(m[1])
        return Interval.from_dates(dt.date(y, 1, 1), dt.date(y + 1, 1, 1), "year"), "abs_year"
    m = re.fullmatch(r"(?:the )?(early|mid|late)?[ -]?(?:the )?'?(\d{3}0|\d0)s", t)
    if m:
        dec = int(m[2])
        if dec < 100:
            dec += 1900 if dec >= 30 else 2000
        lo, hi = {"early": (0, 4), "mid": (3, 7), "late": (6, 10), None: (0, 10)}[m[1]]
        a, b = dt.date(dec + lo, 1, 1), dt.date(dec + hi, 1, 1)
        return Interval.from_dates(a, b, "decade" if m[1] is None else "range"), "abs_decade"
    m = re.fullmatch(r"(?:the )?(early|mid|late)[ -](1\d{3}|20\d{2})", t)
    if m:
        y = int(m[2])
        lo, hi = {"early": (1, 5), "mid": (5, 9), "late": (9, 13)}[m[1]]
        b = dt.date(y + 1, 1, 1) if hi == 13 else dt.date(y, hi, 1)
        return Interval.from_dates(dt.date(y, lo, 1), b, "range"), "abs_part_year"
    m = re.fullmatch(r"(?:the )?(spring|summer|fall|autumn|winter)(?: of)? (\d{4})", t)
    if m:
        a, b = _season(m[1], int(m[2]))
        return Interval.from_dates(a, b, "season"), "abs_season"
    m = re.fullmatch(r"(?:the )?(early|late)[ -](spring|summer|fall|autumn|winter)(?: of)? (\d{4})", t)
    if m:
        a, b = _season(m[2], int(m[3]))
        mid = a + (b - a) / 2
        iv = _iv(a, mid, "range") if m[1] == "early" else _iv(mid, b, "range")
        return (iv, "abs_part_season") if iv else None
    m = re.fullmatch(rf"(?:the )?(first|second|third|fourth|last|1|2|3|4) (week|weekend) of ({_M})(?: (\d{{4}}))?", t)
    if m:
        mon = MONTHS[m[3]]
        a, b = month_bounds(int(m[4]), mon) if m[4] else _closest_month(mon, r.day, r.future)
        k = ORDINALS[m[1]]
        if m[2] == "week":
            if k == -1:
                return Interval.from_dates(b - dt.timedelta(days=7), b, "week"), "abs_week_of_month"
            s = a + dt.timedelta(days=7 * (k - 1))
            return Interval.from_dates(s, min(s + dt.timedelta(days=7), b), "week"), "abs_week_of_month"
        sats = [a + dt.timedelta(days=i) for i in range((b - a).days) if (a + dt.timedelta(days=i)).weekday() == 5]
        if not sats:
            return None
        s = sats[-1] if k == -1 else sats[min(k, len(sats)) - 1]
        return Interval.from_dates(s, s + dt.timedelta(days=2), "weekend"), "abs_weekend_of_month"
    m = re.fullmatch(rf"(?:the )?(?:last|final) (two|2|three|3) weeks of ({_M})(?: (\d{{4}}))?", t)
    if m:
        mon = MONTHS[m[2]]
        a, b = month_bounds(int(m[3]), mon) if m[3] else _closest_month(mon, r.day, r.future)
        n = _num(m[1]) or 2
        return Interval.from_dates(b - dt.timedelta(days=7 * n), b, "range"), "abs_last_weeks_of_month"
    return None


def _day(y: int, mo: int, d: int, rule: str) -> tuple[Interval, str] | None:
    try:
        a = dt.date(y, mo, d)
    except ValueError:
        return None
    return Interval.from_dates(a, a + dt.timedelta(days=1), "day"), rule


def _unit_window(n: int, unit: str, anchor: dt.date, few: bool) -> tuple[Interval, str] | None:
    """Window of ``n`` units before ``anchor`` ("N units ago" / "N units before X")."""
    unit = unit.rstrip("s") if unit != "days" else "day"
    if unit == "day":
        if few:
            return Interval.from_dates(
                anchor - dt.timedelta(days=5), anchor - dt.timedelta(days=1), "range"
            ), "few_days"
        a = anchor - dt.timedelta(days=n)
        return Interval.from_dates(a, a + dt.timedelta(days=1), "day"), "n_days"
    if unit == "week":
        if few:
            return (
                Interval.from_dates(anchor - dt.timedelta(days=35), anchor - dt.timedelta(days=14), "range"),
                "few_weeks",
            )
        a = anchor - dt.timedelta(days=7 * n)
        return Interval.from_dates(a, a + dt.timedelta(days=7), "week"), "n_weeks"
    if unit == "weekend":
        s = weekend_before(anchor)
        s -= dt.timedelta(days=7 * (n - 1))
        return Interval.from_dates(s, s + dt.timedelta(days=2), "weekend"), "n_weekends"
    if unit == "month":
        if few:
            a = add_months(anchor, -5).replace(day=1)
            b = add_months(anchor, -1).replace(day=1)
            iv = _iv(a, b, "range")
            return (iv, "few_months") if iv else None
        mm = add_months(anchor.replace(day=1), -n)
        a, b = month_bounds(mm.year, mm.month)
        return Interval.from_dates(a, b, "month"), "n_months"
    if unit == "year":
        if few:
            return Interval.from_dates(dt.date(anchor.year - 5, 1, 1), dt.date(anchor.year - 1, 1, 1), "range"), "few_y"
        y = anchor.year - n
        return Interval.from_dates(dt.date(y, 1, 1), dt.date(y + 1, 1, 1), "year"), "n_years"
    return None


def _rel_core(t: str, r: Ref) -> tuple[Interval, str] | None:
    """Expressions relative to the reference date ``r.day``."""
    d = r.day
    one = dt.timedelta(days=1)
    fixed = {
        "yesterday": (d - one, d, "day"), "today": (d, d + one, "day"), "tonight": (d, d + one, "day"),
        "this morning": (d, d + one, "day"), "this afternoon": (d, d + one, "day"),
        "this evening": (d, d + one, "day"), "earlier today": (d, d + one, "day"), "last night": (d - one, d, "day"),
        "yesterday morning": (d - one, d, "day"), "yesterday evening": (d - one, d, "day"),
        "the day before yesterday": (d - 2 * one, d - one, "day"), "tomorrow": (d + one, d + 2 * one, "day"),
        "the day after tomorrow": (d + 2 * one, d + 3 * one, "day"), "the other day": (d - 7 * one, d, "range"),
        "last week": (d - 7 * one, d, "week"), "the past week": (d - 7 * one, d + one, "week"),
        "this week": (week_monday(d), week_monday(d) + 7 * one, "week"),
        "next week": (d + one, d + 8 * one, "week"), "earlier this week": (week_monday(d), d + one, "range"),
        "a week ago": (d - 7 * one, d, "week"), "a couple of days ago": (d - 3 * one, d - one, "range"),
    }  # fmt: skip
    if t in fixed:
        a, b, g = fixed[t]
        iv = _iv(a, b, g)
        return (iv, "rel_" + t.replace(" ", "_")) if iv else None
    m = re.fullmatch(r"(last|this|next|past|the past|this past|the coming|coming) weekend", t)
    if m:
        s = weekend_before(d) if m[1] in ("last", "past", "the past", "this past") else weekend_this(d)
        if m[1] == "next":
            s = weekend_this(d) + dt.timedelta(days=7) if d.weekday() >= 5 else weekend_this(d)
        return Interval.from_dates(s, s + 2 * one, "weekend"), "rel_weekend"
    m = re.fullmatch(r"(last|this|next|earlier this) (month|year)", t)
    if m:
        if m[2] == "month":
            k = {"last": -1, "this": 0, "next": 1, "earlier this": 0}[m[1]]
            mm = add_months(d.replace(day=1), k)
            a, b = month_bounds(mm.year, mm.month)
            if m[1] == "earlier this":
                return Interval.from_dates(a, d + one, "range"), "rel_earlier_this_month"
            return Interval.from_dates(a, b, "month"), "rel_month"
        k = {"last": -1, "this": 0, "next": 1, "earlier this": 0}[m[1]]
        y = d.year + k
        if m[1] == "earlier this":
            return Interval.from_dates(dt.date(y, 1, 1), d + one, "range"), "rel_earlier_this_year"
        return Interval.from_dates(dt.date(y, 1, 1), dt.date(y + 1, 1, 1), "year"), "rel_year"
    m = re.fullmatch(rf"(last|this|next|this past|past|on|this coming|coming)? ?({_WD})(?: (morning|afternoon|evening|night))?",
                     t)  # fmt: skip
    if m:
        wd = WEEKDAYS[m[2]]
        mod = m[1]
        if mod in ("last", "this past", "past"):
            day = weekday_before(d, wd)
        elif mod in ("next", "this coming", "coming"):
            day = weekday_after(d, wd)
        elif mod == "this":
            day = week_monday(d) + dt.timedelta(days=wd)
        else:
            if d.weekday() == wd:
                day = d
            else:
                day = weekday_after(d, wd) if r.future else weekday_before(d, wd)
        return Interval.from_dates(day, day + one, "day"), "rel_weekday"
    m = re.fullmatch(rf"({_NUM}) {_UNIT} ago", t)
    if m:
        n = _num(m[1])
        if n is None:
            return None
        return _unit_window(n, m[2], d, m[1] in FEW_WORDS)
    m = re.fullmatch(r"(last|this|next) (spring|summer|fall|autumn|winter)", t)
    if m:
        y = d.year
        a, b = _season(m[2], y)
        if m[1] == "last":
            while b > d:
                y -= 1
                a, b = _season(m[2], y)
        elif m[1] == "next":
            while a <= d:
                y += 1
                a, b = _season(m[2], y)
        return Interval.from_dates(a, b, "season"), "rel_season"
    m = re.fullmatch(r"(?:the )?(spring|summer|fall|autumn|winter)", t)
    if m:
        best: tuple[dt.date, dt.date] | None = None
        for y in (d.year - 1, d.year, d.year + 1):
            a, b = _season(m[1], y)
            if a <= d < b:
                best = (a, b)
                break
            if best is None or abs((a - d).days) < abs((best[0] - d).days):
                best = (a, b)
        assert best is not None
        return Interval.from_dates(best[0], best[1], "season"), "rel_season_closest"
    return None


def _anchored(t: str, r: Ref) -> tuple[Interval, str] | None:
    """ "<offset> before/after <X>" and "the week of <X>" with an absolute or relative anchor X."""
    one = dt.timedelta(days=1)
    m = re.fullmatch(r"(?:the |a |on the |on a |in the )?week of (.+)", t)
    if m:
        x = _core(m[1], r, True)
        if x is not None and not x[0].open_start and not x[0].open_end:
            dd = dt.date.fromordinal(x[0].start)
            mon = week_monday(dd)
            return Interval.from_dates(mon, mon + 7 * one, "week"), "anch_week_of"
        m2 = re.fullmatch(rf"({_M}) (\d{{1,2}}) (?:to|-|through) (\d{{1,2}})(?: (\d{{4}}))?", m[1])
        if m2:
            y = int(m2[4]) if m2[4] else None
            a = (
                _closest_year_day(MONTHS[m2[1]], int(m2[2]), r.day)
                if y is None
                else dt.date(y, MONTHS[m2[1]], int(m2[2]))
            )
            if a is None:
                return None
            try:
                b = a.replace(day=int(m2[3])) + one
            except ValueError:
                return None
            iv = _iv(a, b, "range")
            return (iv, "anch_week_of_range") if iv else None
        return None
    m = re.fullmatch(
        rf"(?:the |a |on the |on a |in the |last )?(?:({_NUM}) )?(day|days|week|weeks|weekend|weekends|month|months|"
        rf"year|years|{_WD})s? (before|after|prior to) (.+)",
        t,
    )
    if m:
        x = _core(m[4], r, True)
        if x is None or x[0].open_start or x[0].open_end:
            return None
        xa, xb = dt.date.fromordinal(x[0].start), dt.date.fromordinal(x[0].end)
        unit = m[2]
        before = m[3] in ("before", "prior to")
        ntok = m[1]
        n = _num(ntok) if ntok else 1
        if n is None:
            return None
        few = ntok in FEW_WORDS if ntok else False
        if unit in WEEKDAYS:
            wd = WEEKDAYS[unit]
            day = weekday_before(xa, wd) if before else weekday_after(xb - one, wd)
            return Interval.from_dates(day, day + one, "day"), "anch_weekday"
        u = unit.rstrip("s")
        if before:
            if u == "weekend":
                s = weekend_before(xa) - dt.timedelta(days=7 * (n - 1))
                return Interval.from_dates(s, s + 2 * one, "weekend"), "anch_weekend_before"
            return _unit_window(n, u, xa, few)
        if u == "weekend":
            s = weekend_this(xb) + dt.timedelta(days=7 * (n - 1))
            if s < xb:
                s += dt.timedelta(days=7)
            return Interval.from_dates(s, s + 2 * one, "weekend"), "anch_weekend_after"
        if u == "day":
            if few:
                return Interval.from_dates(xb, xb + 4 * one, "range"), "anch_few_days_after"
            a = xb - one + dt.timedelta(days=n)
            return Interval.from_dates(a, a + one, "day"), "anch_days_after"
        if u == "week":
            a = xb + dt.timedelta(days=7 * (n - 1))
            return Interval.from_dates(a, a + 7 * one, "week"), "anch_weeks_after"
        if u == "month":
            mm = add_months(xa.replace(day=1), n)
            a, b = month_bounds(mm.year, mm.month)
            return Interval.from_dates(a, b, "month"), "anch_months_after"
        y = xa.year + n
        return Interval.from_dates(dt.date(y, 1, 1), dt.date(y + 1, 1, 1), "year"), "anch_years_after"
    return None


def _core(t: str, r: Ref, ctx: bool = False) -> tuple[Interval, str] | None:
    t = _HEDGE.sub("", t.strip())
    t = re.sub(r"^(?:on|in|at|of|during|the|for)\s+", "", t) if re.match(r"^(?:on|in|at|of|during|for)\s", t) else t
    if t.startswith("the ") and not re.match(r"the (week|weekend|day|past|other|beginning|start|middle|end|last|first|"
                                              r"second|third|fourth|month|year|spring|summer|fall|autumn|winter|early|"
                                              r"mid|late|\d)", t):  # fmt: skip
        t = t[4:]
    for f in (_rel_core, _anchored):
        out = f(t, r)
        if out is not None:
            return out
    return _abs_core(t, r, ctx)


def _range(x: str, y: str, r: Ref) -> tuple[Interval, str] | None:
    """BETWEEN core: "X and Y" / "X to Y"; Y's year (and month) complete X ("October 19 and 24, 2023")."""
    yr = re.search(r"(\d{4})$", y)
    if yr and not re.search(r"\d{4}", x):
        if re.fullmatch(r"\d{1,2}", x) and re.match(rf"({_M}) ", y) is None and re.search(rf"({_M})", y):
            x = f"{x} {re.search(rf'({_M})', y)[1]} {yr[1]}"  # type: ignore[index]
        else:
            x = f"{x} {yr[1]}"
    mx = re.fullmatch(rf"({_M}) (\d{{1,2}})", x)
    if re.fullmatch(r"\d{1,2}(?: \d{4})?", y) and mx:
        y = f"{mx[1]} {y}"
    m_x = re.fullmatch(rf"({_M}) (\d{{1,2}}) (\d{{4}})", x)
    if m_x and re.fullmatch(r"\d{1,2} \d{4}", y):
        y = f"{m_x[1]} {y}"
    a = _core(x, r, True)
    b = _core(y, r, True)
    if a is None or b is None:
        return None
    if b[0].end <= a[0].start:
        return None
    return Interval(a[0].start, b[0].end, "range"), "between"


def parse(text: str, ref: dt.date, prev: dt.date | None = None, future: bool | None = None) -> Parsed | None:
    """Normalise one temporal expression against the reference date.

    Parameters
    ----------
    text : str
        The expression, optionally with its preposition ("before Mar 2000", "in the past two weeks", "yesterday").
    ref : datetime.date
        Reference date (question time tau_q or session time tau_s).
    prev : datetime.date or None
        Previous session date (only for "since we last talked").
    future : bool or None
        Tense preference for bare weekdays and month names; None = detect a future cue in ``text``.

    Returns
    -------
    Parsed or None
        The interval, predicate type, span kind and rule; None if the expression is not understood.

    Example
    -------
    >>> parse("yesterday", dt.date(2023, 5, 8)).interval.iso()
    '[2023-05-07, 2023-05-08) day'
    """
    t = clean(text)
    if not t:
        return None
    r = Ref(ref, prev, future_cue(text) if future is None else future)
    t = _HEDGE.sub("", t)
    one = dt.timedelta(days=1)
    if re.fullmatch(r"(?:ever )?since (?:we|i) (?:last )?(?:talked|spoke|chatted|met|caught up)(?: last)?|since our last "
                    r"(?:chat|talk|conversation|call)|since (?:the )?last time (?:we|i) (?:talked|spoke|chatted)", t):  # fmt: skip
        if prev is None or prev >= ref:
            return None
        return Parsed(Interval.from_dates(prev, ref + one, "range"), "BETWEEN", "RELATIVE", "since_last_talk")
    m = re.fullmatch(
        rf"(?:(?:in|during|over|within|for) )?(?:the )?(?:past|last|previous|recent) (?:({_NUM}) )?{_UNIT}", t
    )
    if m and (m[1] or t.startswith(("the ", "in ", "during ", "over ", "within ", "for ", "past ", "previous "))):
        n = _num(m[1]) if m[1] else 1
        if n is None:
            return None
        u = m[2].rstrip("s")
        if u == "day":
            a = ref - dt.timedelta(days=n)
        elif u == "week":
            a = ref - dt.timedelta(days=7 * n)
        elif u == "weekend":
            a = weekend_before(ref) - dt.timedelta(days=7 * (n - 1))
        elif u == "month":
            a = add_months(ref, -n)
        else:
            a = add_months(ref, -12 * n)
        return Parsed(Interval.from_dates(a, ref + one, "range"), "LAST_N", "DURATION", "last_n")
    m = re.fullmatch(r"(?:since|from) the (?:start|beginning) of (?:the|this) (year|month|week)", t)
    if m:
        a = {"year": ref.replace(month=1, day=1), "month": ref.replace(day=1), "week": week_monday(ref)}[m[1]]
        return Parsed(Interval(a.toordinal(), POS_INF, "open"), "AFTER", "RELATIVE", "since_start_of")
    m = re.fullmatch(r"(?:in |during )?(?:the )?(?:middle|first half|second half) of (?:the|this) (year|month)", t)
    if m:
        return None
    m = re.fullmatch(
        r"(?:on the night of |the night of )?(?:between |from )?(.+?) (?:and|to|until|till|through|-) (.+)", t
    )
    if m and (t.startswith(("between", "from", "on the night", "the night")) or re.search(r"\d", m[1])):
        out = _range(m[1], m[2], r)
        if out is not None:
            return Parsed(out[0], "BETWEEN", "RANGE", out[1])
    m = re.fullmatch(r"(before|prior to|until|till|up to|up until|by|no later than|earlier than) (.+)", t)
    if m:
        x = _core(m[2], r, True)
        if x is None or x[0].open_start:
            return None
        b = x[0].start if m[1] in ("before", "prior to", "earlier than") else x[0].end
        return Parsed(Interval(NEG_INF, b, "open"), "BEFORE", "DATE", "before_" + x[1])
    m = re.fullmatch(r"(after|since|starting|starting from|starting in|beginning|from|later than|following) (.+)", t)
    if m:
        x = _core(m[2], r, True)
        if x is None or x[0].open_end:
            return None
        lo = x[0].end if m[1] in ("after", "later than", "following") else x[0].start
        return Parsed(Interval(lo, POS_INF, "open"), "AFTER", "DATE", "after_" + x[1])
    m = re.fullmatch(r"as of (.+)", t)
    if m:
        x = _core(m[1], r, True)
        if x is None:
            return None
        return Parsed(x[0], "AT", "DATE", "asof_" + x[1])
    ctx = bool(re.match(r"(in|on|during|of|at|for|last|this|next|early|mid|late|the month of) ", t))
    x = _core(t, r, ctx)
    if x is None:
        return None
    iv, rule = x
    kind = "RELATIVE" if rule.startswith(("rel_", "n_", "few_", "anch_")) else "DATE"
    if iv.gran in ("range",) and rule == "between":
        kind = "RANGE"
    return Parsed(iv, _ptype_for(iv), kind, rule)
