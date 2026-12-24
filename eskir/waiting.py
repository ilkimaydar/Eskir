"""What hiding an older note gains, counted with four rates and four constants, and what waiting for the question adds.

A changed pair is an older and a newer note about the same thing with different values. A question about it is a "now"
question (the older note misleads) or a "past" question (the older note is needed). `pi` is the share of past questions;
for every question about a changed pair there are `lam` other questions, which need a note that nothing replaced. All gains
are accuracy per question about a changed pair, against the memory that shows everything. THEORY.md, sections 2 to 4. The
model of `bound`, `value` and `border` is the cost-loss model of decision theory, not ours.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

KINDS = ("now", "past", "other")
GRID = tuple(i / 20 for i in range(21))
Point = tuple[float, float]                              # share of changed pairs found, share of unreplaced needed notes hit


@dataclass(frozen=True)
class Costs:
    """Accuracy lost by a reader: b, an outdated note beside the current one; c1, the current note hidden (now questions);
    c, the older note hidden (past questions); c0, the needed note hidden (other questions)."""
    b: float
    c: float
    c0: float
    c1: float = 0.0


@dataclass(frozen=True)
class Rates:
    """What a design hides, from labels alone. p1: all outdated notes hidden and the current one kept (now); p2: the current
    note hidden (now); p3: a needed older note hidden (past); p4: a needed note hidden (other)."""
    p1: float
    p2: float
    p3: float
    p4: float


def gains(r: Rates, k: Costs) -> dict[str, float]:
    """Expected change of accuracy for each kind of question, if the design acts independently of how the reader answers. The counted
    change has the covariance of the two on top (THEORY.md, Statement 1)."""
    return {"now": k.b * r.p1 - k.c1 * r.p2, "past": -k.c * r.p3, "other": -k.c0 * r.p4}


def mix(g: Mapping[str, float], pi: float, lam: float) -> float:
    return (1 - pi) * g["now"] + pi * g["past"] + lam * g["other"]


def bound(pi: float, b: float, c: float) -> float:
    """Largest value of waiting for any test: reached by a test without errors."""
    return min(pi * c, (1 - pi) * b)


def border(b: float, c: float, r1: float, r2: float) -> float:
    """From this share of past questions on, marking and waiting never does worse than closing on arrival, whatever the pair
    test, if a now question is read as a past one with probability `r1` and a past one as a now question with `r2`. Below it,
    the answer depends on the test."""
    d = r1 * b + (1 - r2) * c
    return r1 * b / d if d > 0 else 0.0


def gain_function(points: Sequence[Point], cost: float) -> Callable[[float], float]:
    """R(y): the most that a test with these operating points can gain if hiding one replaced note is worth y."""
    p = [(0.0, 0.0), *points]
    return lambda y: max(t * y - cost * f for t, f in p)


def value(points: Sequence[Point], pi: float, lam: float, k: Costs, r1: float = 0.0, r2: float = 0.0) -> float:
    """Best rule that hides marked notes only when the question is read as "now" minus best rule on arrival, same test."""
    r = gain_function(points, lam * k.c0)
    late = (1 - r1) * r((1 - pi) * k.b - pi * k.c * r2 / (1 - r1)) if r1 < 1 else 0.0
    return late - r((1 - pi) * k.b - pi * k.c)


def needs_older(pi: float, still_holds: float) -> float:
    """Share of the questions about pairs of a kind of fact that need the older note: they look back, or it still holds."""
    return pi + (1 - pi) * still_holds


def safe_to_close(pi: float, still_holds: float, b: float, c: float) -> bool:
    """Closing this kind of fact at once gains more than it loses, with a test without false alarms. `still_holds`: probability
    that the older fact still holds at the time asked about; its value at the begin of the newer fact is an upper value."""
    return needs_older(pi, still_holds) * (b + c) < b


def question_adds(pi: float, still_holds: float, b: float, c: float) -> float:
    """What a router adds that tells whether the question looks back, but not whether the older fact has ended, for a test without
    errors; a test without false alarms that finds a share t of the pairs adds t times as much (THEORY.md, Statement 4)."""
    return min(pi * c, (1 - pi) * max(0.0, (1 - still_holds) * b - still_holds * c))


def end_adds(pi: float, still_holds: float, b: float, c: float) -> float:
    """What a stated end adds on top of the router, for a test without errors: who knows both gains min(q c, (1 - q) b) more than
    closing by kind. With a test that misses pairs it is t times as much."""
    q = needs_older(pi, still_holds)
    return min(q * c, (1 - q) * b) - question_adds(pi, still_holds, b, c)


def means(kind: Mapping[str, str], right: Mapping[str, Mapping[str, bool]], plain: str = "plain") -> dict[str, dict[str, float]]:
    """Measured change of accuracy against `plain` for every design and kind of question."""
    ids = {k: [q for q in kind if kind[q] == k] for k in KINDS}
    return {d: {k: sum(float(by[q]) - float(right[plain][q]) for q in v) / len(v) if v else 0.0 for k, v in ids.items()} for d, by in right.items()}


def measured(kind: Mapping[str, str], cluster: Mapping[str, str], right: Mapping[str, Mapping[str, bool]], early: str, late: str, better: str,
             plain: str = "plain", own: float | None = None, grid: Sequence[float] = GRID, n_boot: int = 10000, seed: int = 20261224) -> dict[str, Any]:
    """From answers, for every share pi: `waiting` = gain of design `late` minus the larger of 0 and the gain of `early`;
    `seeing better` = gain of design `better` minus gain of `late`. Each kind of question is weighted to the share pi, the
    number of other questions per changed pair stays. `own`: the share in the source's own questions. Intervals from
    resampled clusters (question, case, dialogue or person). `noise of the curve`: mean absolute distance between a resampled
    curve of waiting and the measured one, the error that a right prediction would have by chance."""
    ids = {k: [q for q in kind if kind[q] == k] for k in KINDS}
    n = {k: len(v) for k, v in ids.items()}
    pairs = n["now"] + n["past"]
    if not pairs:
        return {"n": n}
    if not n["now"] or not n["past"]:                                    # one kind only: one point, at 0 or at 1
        grid, own = (0.0 if n["now"] else 1.0,), None
    cs = sorted({cluster[q] for v in ids.values() for q in v})
    at = {c: i for i, c in enumerate(cs)}
    part: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for k in KINDS:
        for d in (early, late, better):
            s, m = np.zeros(len(cs)), np.zeros(len(cs))
            for q in ids[k]:
                s[at[cluster[q]]] += float(right[d][q]) - float(right[plain][q]); m[at[cluster[q]]] += 1
            part[k, d] = (s, m)
    lam = n["other"] / pairs
    pis = np.array([*grid, n["past"] / pairs if own is None else own])

    def curve(w: np.ndarray) -> np.ndarray:
        g = []
        for d in (early, late, better):
            m = [float(w @ part[k, d][0]) / max(float(w @ part[k, d][1]), 1e-9) for k in KINDS]
            g.append((1 - pis) * m[0] + pis * m[1] + lam * m[2])
        return np.stack([*g, g[1] - np.maximum(g[0], 0), g[2] - g[1]])
    one = curve(np.ones(len(cs)))
    rng = np.random.default_rng(seed)
    boot = np.stack([curve(np.bincount(rng.integers(0, len(cs), len(cs)), minlength=len(cs)).astype(float)) for _ in range(n_boot)])
    lo, hi = np.quantile(boot, 0.025, axis=0), np.quantile(boot, 0.975, axis=0)
    names = (early, late, better, "waiting", "seeing better")
    row = lambda i: {"pi": round(float(pis[i]), 4), **{x: [round(float(v), 4) for v in (one[j, i], lo[j, i], hi[j, i])] for j, x in enumerate(names)}}  # noqa: E731
    noise = float(np.mean(np.abs(boot[:, 3, :-1] - one[3, :-1])))
    return {"n": n, "clusters": len(cs), "lam": round(lam, 4), "own share": row(len(pis) - 1), "curve": [row(i) for i in range(len(pis) - 1)], "noise of the curve": round(noise, 4)}


def against_trivial(predicted: Sequence[float], seen: Sequence[float], constant: float = 0.03, share: float = 0.5) -> dict[str, Any]:
    """Mean absolute error of a predicted curve beside those of two predictions without content. The prediction passes if its
    error is at most `share` of both."""
    e = lambda p: float(np.mean(np.abs(np.asarray(p, float) - np.asarray(seen, float))))  # noqa: E731
    a, z, c = e(predicted), e([0.0] * len(seen)), e([constant] * len(seen))
    return {"error": round(a, 4), "error of 'nothing'": round(z, 4), "error of 'a constant'": round(c, 4), "ratio": round(a / max(min(z, c), 1e-9), 4), "passes": a <= min(z, c) * share}
