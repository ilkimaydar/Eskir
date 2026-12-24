"""What an outdated and a missing note cost a reader, from controlled contexts (items.py).

b   now items:  accuracy with the needed note alone minus accuracy with the older note beside it
c1  now items:  accuracy with both notes minus accuracy with the older note alone: price of hiding the current note
c   past items: accuracy with both notes minus accuracy with the newer note alone
c0  now items:  accuracy with the needed note alone minus accuracy with neither: price of hiding a note that nothing replaced
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .items import Item, grade, prompt
from .waiting import Costs

Answers = dict[str, list[str]]                           # "source|item|context|form" -> [grade, response]


def key(it: Item, context: str, form: str) -> str:
    return f"{it.source}|{it.iid}|{context}|{form}"


def first_contexts(it: Item) -> tuple[str, str]:
    """The two contexts that give b (now) or c (past)."""
    return ("both", "outdated") if it.source.endswith(", past") else ("needed", "both")


def ask(engine: Any, jobs: Sequence[tuple[Item, str, str]], got: Answers, max_new: int = 24) -> None:
    out = engine.chat([prompt(it, c, f) for it, c, f in jobs], max_new=max_new)
    for (it, c, f), r in zip(jobs, out):
        got[key(it, c, f)] = [grade(it, r), r.rsplit("</think>", 1)[-1].strip()[:160]]


def interval(d: Sequence[float], n_boot: int = 10000, seed: int = 20261224) -> list[float]:
    """Mean with a 95 percent bootstrap interval over items."""
    x = np.asarray(d, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))].mean(1)
    return [round(float(v), 4) for v in (x.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975))]


def gap(got: Answers, source: str, c1: str, c2: str, form: str) -> dict[str, Any] | None:
    """accuracy(c1) - accuracy(c2) over the items of a source that have both answers."""
    ids = sorted({k.split("|")[1] for k in got if k.split("|")[0] == source})
    p = [(got[f"{source}|{i}|{c1}|{form}"][0] == "right", got[f"{source}|{i}|{c2}|{form}"][0] == "right") for i in ids
         if f"{source}|{i}|{c1}|{form}" in got and f"{source}|{i}|{c2}|{form}" in got]
    if len(p) < 5:
        return None
    return {"n": len(p), c1: round(float(np.mean([a for a, _ in p])), 4), c2: round(float(np.mean([b for _, b in p])), 4), "gap": interval([float(a) - float(b) for a, b in p])}


def pooled(cells: Sequence[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """Mean over sets with equal weights; the interval treats the sets as independent."""
    v = [x["gap"] for x in cells if x]
    if not v:
        return None
    m, se = float(np.mean([x[0] for x in v])), math.sqrt(sum(((x[2] - x[1]) / 3.92) ** 2 for x in v)) / len(v)
    return {"value": round(m, 4), "ci": [round(m - 1.96 * se, 4), round(m + 1.96 * se, 4)], "sets": len(v)}


def costs(got: Answers, now: Sequence[str], past: Sequence[str], form: str = "A") -> tuple[Costs | None, dict[str, Any]]:
    """The four constants for a reader, as means over the named sets, never below 0."""
    d = {"b": pooled([gap(got, s, "needed", "both", form) for s in now]), "c": pooled([gap(got, s, "both", "outdated", form) for s in past]),
         "c0": pooled([gap(got, s, "needed", "neither", form) for s in now]), "c1": pooled([gap(got, s, "both", "outdated", form) for s in now])}
    k = Costs(*(max(d[x]["value"], 0.0) for x in ("b", "c", "c0", "c1"))) if all(d.values()) else None
    if k and k.b + k.c > 0:
        d["largest bound"] = {"share of past questions": round(k.b / (k.b + k.c), 4), "value of waiting": round(k.b * k.c / (k.b + k.c), 4)}
    return k, d
