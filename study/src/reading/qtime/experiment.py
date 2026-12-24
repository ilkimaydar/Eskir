"""One pair model, six designs, the same number of tests: which notes each design hides, what that should be worth according to
the account with four rates, and what the answers of a reader say."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any, Callable, Collection, Mapping, Sequence

import numpy as np
from memeval.answer import Context, day
from memeval.embed import Cached

from . import study, waiting
from .judge import FACT_KINDS, ONE_VALUE, Judge, Pair
from .limit import cross_thresholds, folds, loss_allowed, threshold
from .sets import TestSet, says_other_value
from .waiting import Costs, Rates

A, B, C_, D = "A close on arrival", "B mark on arrival, router", "C test when asked", "D test when asked, router"
E, F = "E close on arrival, by kind", "F mark on arrival by kind, router"
DESIGNS = {A: "arrive", E: "arrive, by kind", B: "arrive+router", F: "arrive, by kind+router", C_: "ask", D: "ask+router"}
KINDS = waiting.KINDS
Part = tuple[Sequence[study.Case], Mapping[str, Context], Mapping[str, float], Mapping[str, str]]        # cases, plain contexts, router, questions that count


def candidates(ts: TestSet, embed: Cached, k: int = 30, depth: int = 20, tests: int = 10, log: Callable[[str], None] = print, labelled_only: bool = False) -> list[study.Case]:
    """Lists of candidates and all pairs up to rank `tests` at both moments. The log ends at the asked time."""
    cases, _ = study.make_cases(ts.D, ts.Q, embed, k=k, depth=depth, near=tests, partners=tests, speakers=ts.speakers, labelled_only=labelled_only, log=log)
    return cases


def name_kinds(cases: Sequence[study.Case], judge: Judge, depth: int = 20, safe: Collection[str] = ONE_VALUE) -> dict[str, Any]:
    """The pair model names the kind of fact of every pair that it marked on arrival. The mark counts if the kind is in `safe`
    (one value at a time) or if the newer note states the end of the older fact; the score "arrive, by kind" leaves the other
    marks out."""
    pairs, where = [], []
    for n, c in enumerate(cases):
        text = {int(r): u for r, u in zip(c.rows, c.units)} | {r: m for v in c.labelled.values() for _, r, m in v}
        c.each["arrive, by kind"] = {r: [(k, -math.inf) for k, _ in v] for r, v in c.each["arrive"].items()}
        for r, v in c.each["arrive"].items():
            newer = {k: w for w, _, k in c.arrive.get(r, [])}
            for i, (k, z) in enumerate(v):
                if z > 0:
                    o, w = text[r], newer[k]
                    pairs.append(Pair(study.note(o), day(o.said_at), study.note(w), day(w.said_at)))
                    where.append((n, r, i, k, z))
    named = judge.fact_kinds(pairs) if pairs else []
    rest = [i for i, a in enumerate(named) if a not in safe]
    over = dict(zip(rest, judge.over([pairs[i] for i in rest]))) if rest else {}
    marks: dict[str, list[list[Any]]] = defaultdict(list)
    for j, ((n, r, i, k, z), a) in enumerate(zip(where, named)):
        ended = bool(over.get(j, 0.0) > 0)
        if a in safe or ended:
            cases[n].each["arrive, by kind"][r][i] = (k, z)
        marks[cases[n].q.qid].append([int(r), int(k), a + "+" * ended])
    for c in cases:
        study.use_tests([c], depth, c.tests)
    seen = Counter(x[2] for v in marks.values() for x in v)
    return {"safe": sorted(safe), "calls": len(pairs) + len(rest), "kinds": dict(sorted(seen.items())), "marks": dict(marks)}


def marks_by_kind(ts: TestSet, cases: Sequence[study.Case], marks: Mapping[str, Sequence[Sequence[Any]]]) -> dict[str, list[int]]:
    """Kind of fact ("I+": the newer note states the end) -> [marks on notes that the question needs, marks on outdated ones];
    labelled notes and the source's own questions only (in the questions that we made, the older note of every pair is needed by construction)."""
    out: dict[str, list[int]] = {}
    for c in cases:
        if c.q.qid in ts.made:
            continue
        need, old = c.places("current"), c.places("superseded")
        for r, _, a in marks.get(c.q.qid, []):
            if r in need or r in old:
                out.setdefault(a, [0, 0])[0 if r in need else 1] += 1
    return dict(sorted(out.items()))


def safe_kinds(marks: Mapping[str, Sequence[int]], border: float | None, few: int = 10, many: int = 30) -> list[str]:
    """Rule of the plan. One value at a time: safe unless, among at least `few` marks, more than the break-even share are on
    needed notes. Several values at a time (marks without a stated end): safe only if this share is below half of the border
    with at least `many` marks.
    Without a border (no reader is misled enough) the definitions decide."""
    if border is None:
        return sorted(ONE_VALUE)
    out = []
    for a, _, _, several in FACT_KINDS:
        need, old = marks.get(a, (0, 0))
        n, share = need + old, need / max(1, need + old)
        if (n >= many and share < border / 2) if several else (n < few or share <= border):
            out.append(a)
    return out


def test_pairs(cases: Sequence[study.Case], judge: Judge, depth: int = 20, tests: int = 3, gate: float = 0.25, labelled_only: bool = False, safe: Collection[str] = ONE_VALUE) -> dict[str, Any]:
    """The model reads every pair up to rank `tests`, once without the question (arrival) and once with it (asked), names the
    kind of fact of every pair that it marks on arrival, and reads every question once (router). Afterwards every score of
    DESIGNS is there."""
    out: dict[str, Any] = {m: study.score_with_model(cases, judge, depth, m, labelled_only=labelled_only, gate=gate, tests=tests) for m in ("arrive", "ask")}
    out["kinds"] = name_kinds(cases, judge, depth, safe)
    odds = judge.present([c.q.text for c in cases])
    out["router"] = {c.q.qid: round(float(v), 3) for c, v in zip(cases, odds)}
    for m in ("arrive", "arrive, by kind", "ask"):
        study.route(cases, m, {q: v > 0 for q, v in out["router"].items()}, m + "+router")
    return out


test_pairs.__test__ = False                              # type: ignore[attr-defined]  # not a test of pytest


def population(ts: TestSet, cases: Sequence[study.Case], plain: Mapping[str, Context]) -> dict[str, str]:
    """The questions that count: the unfiltered context shows the older note of the changed pair (now: beside the newer one;
    past: it is needed), or the needed notes (other)."""
    out = {}
    for c in cases:
        needed, outdated = study.state(c, plain[c.q.qid])
        k = ts.kind[c.q.qid]
        if needed and (k != "now" or outdated):
            out[c.q.qid] = k
    return out


def contexts(cases: Sequence[study.Case], scores: Mapping[str, str], cut: float | Mapping[str, Mapping[str, float]], show: int, budget: int) -> dict[str, dict[str, Context]]:
    """Contexts of every design. `cut`: one threshold for all, or design -> question -> threshold."""
    return {d: {c.q.qid: study.context(c, study.hide_above(c, s, cut if isinstance(cut, (int, float)) else cut[d][c.q.qid]), show, budget) for c in cases} for d, s in scores.items()}


def turned(ctx: Mapping[str, Context]) -> dict[str, Context]:
    """The same notes printed from the newest to the oldest (the prompt says so)."""
    return {q: replace(c, text="\n".join(reversed(c.text.split("\n"))), used=list(reversed(c.used)), newest_first=not c.newest_first) for q, c in ctx.items()}


def better_order(pop: Mapping[str, Mapping[str, str]], right: Mapping[str, Mapping[str, Mapping[str, bool]]], last: str, first: str, least: int = 20) -> dict[str, Any]:
    """Which print order serves a reader better when all notes are shown: mean accuracy over now and past questions, every kind of
    every set with at least `least` questions counted once. Ties go to newest last."""
    cells: dict[str, list[float]] = {last: [], first: []}
    for n, kinds in pop.items():
        for k in ("now", "past"):
            ids = [q for q in kinds if kinds[q] == k]
            if len(ids) >= least and n in right:
                for d in (last, first):
                    cells[d].append(sum(float(right[n][d][q]) for q in ids) / len(ids))
    m = {d: round(sum(v) / len(v), 4) if v else None for d, v in cells.items()}
    return {"accuracy": m, "cells": len(cells[last]), "order": "newest first" if cells[last] and (m[first] or 0) > (m[last] or 0) else "newest last"}


def by_labels(ts: TestSet, cases: Sequence[study.Case], show: int, budget: int) -> dict[str, dict[str, Context]]:
    """Two filters without errors: one closes the older note of every changed pair for all questions, one only for those about
    the present."""
    out: dict[str, dict[str, Context]] = {"L close, by labels": {}, "L wait, by labels": {}}
    for c in cases:
        k = ts.kind[c.q.qid]
        old = {i for g in c.groups("superseded" if k == "now" else "current") for i in g} if k != "other" else set()
        if k == "now":
            old -= {i for g in c.groups() for i in g}
        out["L close, by labels"][c.q.qid] = study.context(c, old, show, budget)
        out["L wait, by labels"][c.q.qid] = study.context(c, old if k == "now" else set(), show, budget)
    return out


def rates(pop: Mapping[str, str], cases: Sequence[study.Case], ctx: Mapping[str, Context]) -> tuple[Rates, dict[str, int]]:
    """The four rates of a design, from labels alone, over the questions that count."""
    n, hit = dict.fromkeys(KINDS, 0), [0, 0, 0, 0]
    for c in cases:
        k = pop.get(c.q.qid)
        if k is None:
            continue
        needed, outdated = study.state(c, ctx[c.q.qid])
        n[k] += 1
        if k == "now":
            hit[0] += needed and not outdated
            hit[1] += not needed
        else:
            hit[2 if k == "past" else 3] += not needed
    m = lambda x, k: x / n[k] if n[k] else 0.0  # noqa: E731
    return Rates(m(hit[0], "now"), m(hit[1], "now"), m(hit[2], "past"), m(hit[3], "other")), n


def cuts(ts: TestSet, cases: Sequence[study.Case], plain: Mapping[str, Context], scores: Mapping[str, str], router: Mapping[str, float], alpha: float,
         confidence: float | None = None) -> dict[str, dict[str, float]]:
    """Calibrated thresholds from questions of the other folds. A design with a router has one per class of question; a store that
    closes on arrival cannot know the class, and gets one for all."""
    fold = folds(c.q.cluster for c in cases)
    out: dict[str, dict[str, float]] = {}
    for d, s in scores.items():
        z, out[d] = study.critical(cases, plain, s), {}
        for side in (True, False):
            mine = [c for c in cases if (router[c.q.qid] > 0 or not s.endswith("+router")) == side]
            th = cross_thresholds({c.q.qid: z[c.q.qid] for c in mine}, {c.q.qid: fold[c.q.cluster] for c in mine}, alpha, confidence) if mine else {}
            out[d].update({c.q.qid: th[fold[c.q.cluster]] for c in mine})
    return out


def carry(source: Part, target: Part, design: str, alpha: float, show: int, budget: int, confidence: float | None = None) -> dict[str, Any]:
    """A cut set on the questions of `source` and used on those of `target` (designs with a router: questions read as "now"):
    share of questions that lose needed evidence, and share of now questions whose outdated notes are all hidden."""
    s = DESIGNS[design]
    use = lambda p: [c for c in p[0] if not s.endswith("+router") or p[2][c.q.qid] > 0]  # noqa: E731
    z = lambda p: [v for v in study.critical(use(p), p[1], s).values() if v is not None]  # noqa: E731
    known, new, mine = z(source), z(target), use(target)
    cut = threshold(known, alpha, confidence)
    r, n = rates(target[3], mine, {c.q.qid: study.context(c, study.hide_above(c, s, cut), show, budget) for c in mine})
    return {"calibration questions": len(known), "cut": finite(cut), "questions": len(new), "loss": round(sum(v > cut for v in new) / max(1, len(new)), 4),
            "loss allowed": round(loss_allowed(alpha, len(new)), 4), "outdated notes hidden": round(r.p1, 4), "now questions": n["now"]}


def needed_hidden(ts: TestSet, pop: Mapping[str, str], cases: Sequence[study.Case], ctx: Mapping[str, Context]) -> dict[str, int]:
    """Source's own questions: how many lose a needed note under a design, and how many now questions get rid of all outdated ones."""
    own = {q: k for q, k in pop.items() if q not in ts.made}
    r, n = rates(own, cases, ctx)
    return {"questions": len(own), "lose a needed note": round(r.p2 * n["now"] + r.p3 * n["past"] + r.p4 * n["other"]), "outdated notes gone": round(r.p1 * n["now"]), "now questions": n["now"]}


def by_age(p: Part) -> tuple[Part, Part]:
    """The questions whose oldest needed note is young, and those where it is old (halves of the set)."""
    age = {c.q.qid: study.oldest_needed(c) for c in p[0] if c.labelled["current"]}
    mid = float(np.median(list(age.values()))) if age else 0.0
    half = lambda old: ([c for c in p[0] if c.q.qid in age and (age[c.q.qid] <= mid) == old], *p[1:])  # noqa: E731
    return half(False), half(True)


def difference(parts: Mapping[str, tuple[Sequence[str], Mapping[str, str], Mapping[str, Mapping[str, bool]]]], one: str, two: str, n_boot: int = 10000,
               seed: int = 20261224) -> dict[str, Any]:
    """Accuracy of design `one` minus that of `two`: mean over the sets with equal weights, clusters resampled inside every
    set. `parts`: set -> (questions, cluster of every question, answers right by design)."""
    rng, tot, each = np.random.default_rng(seed), np.zeros(n_boot), {}
    for name, (ids, cluster, right) in parts.items():
        cl = sorted({cluster[q] for q in ids})
        at = {c: i for i, c in enumerate(cl)}
        s, m = np.zeros(len(cl)), np.zeros(len(cl))
        for q in ids:
            s[at[cluster[q]]] += float(right[one][q]) - float(right[two][q])
            m[at[cluster[q]]] += 1
        w = rng.integers(0, len(cl), (n_boot, len(cl)))
        tot += s[w].sum(1) / m[w].sum(1) / len(parts)
        each[name] = round(float(s.sum() / m.sum()), 4)
    return {"difference": round(float(np.mean(list(each.values()))), 4), "ci": [round(float(np.quantile(tot, u)), 4) for u in (0.025, 0.975)], "sets": each}


def own_share(ts: TestSet, pop: Mapping[str, str]) -> float:
    """Share of past questions among the source's own questions about changed pairs."""
    n = [k for q, k in pop.items() if k != "other" and q not in ts.made]
    return sum(k == "past" for k in n) / len(n) if n else 0.0


def reading_errors(pop: Mapping[str, str], router: Mapping[str, float]) -> tuple[float, float, dict[str, int]]:
    """r1: now questions that the router takes for past ones; r2: past questions that it takes for now ones."""
    now, past = [router[q] <= 0 for q, k in pop.items() if k == "now"], [router[q] > 0 for q, k in pop.items() if k == "past"]
    m = lambda v: sum(v) / len(v) if v else 0.0  # noqa: E731
    return m(now), m(past), {"now": len(now), "past": len(past)}


def predict(rt: Mapping[str, Rates], costs: Costs, lam: float, pis: Sequence[float], early: str = A, late: str = B, better: str = D) -> dict[str, Any]:
    """Needs no answer: the change of accuracy per kind of question for every design, its gain for every share pi, the value
    of waiting (design `late` against the better of `early` and showing all) and of seeing better (`better` minus `late`)."""
    by = {d: waiting.gains(r, costs) for d, r in rt.items()}
    g = {d: [waiting.mix(v, pi, lam) for pi in pis] for d, v in by.items()}
    return {"pi": [round(x, 4) for x in pis], "by kind": {d: {k: round(x, 4) for k, x in v.items()} for d, v in by.items()}, "gain": {d: [round(x, 4) for x in v] for d, v in g.items()},
            "waiting": [round(l - max(e, 0.0), 4) for e, l in zip(g[early], g[late])], "seeing better": [round(d - l, 4) for l, d in zip(g[late], g[better])],
            "bound": [round(waiting.bound(pi, max(costs.b, 0.0), max(costs.c, 0.0)), 4) for pi in pis]}


def compare(pred: Mapping[str, Any], meas: Mapping[str, Any], seen: Mapping[str, Mapping[str, float]], designs: Sequence[str] = (A, B, D)) -> dict[str, Any]:
    """Predicted against measured: the curve of waiting beside the trivial predictions, the place of its predicted peak, and
    the means per kind of question that the curve is made of."""
    m = {r["pi"]: r for r in meas["curve"]}
    at = {x: i for i, x in enumerate(pred["pi"])}
    grid = [x for x in m if x in at]
    p, w = [pred["waiting"][at[x]] for x in grid], [m[x]["waiting"][0] for x in grid]
    top = max(range(len(grid)), key=lambda i: p[i])
    cells = {f"{d[0]}, {k}": [pred["by kind"][d][k], round(seen[d][k], 4)] for d in designs for k in KINDS if meas["n"][k]}
    return {**waiting.against_trivial(p, w), "predicted peak": [grid[top], p[top]], "measured there": m[grid[top]]["waiting"],
            "largest excess over the bound": round(max(v - pred["bound"][at[x]] for x, v in zip(grid, w)), 4), "means per kind, predicted and measured": cells,
            "mean error of these means": round(sum(abs(a - b) for a, b in cells.values()) / len(cells), 4)}


def answers(ts: TestSet, cases: Sequence[study.Case], ctx: Mapping[str, Mapping[str, Context]], ids: Sequence[str], engine: Any, prompts: Mapping[str, str],
            messages: Callable[..., list[dict[str, str]]], max_new: int = 48) -> tuple[dict[str, dict[str, bool]], dict[str, dict[str, str]], dict[str, dict[str, bool]]]:
    """Every distinct context of a question is answered once; designs with the same context share the answer. By design and
    question: is the answer right, its text, and does it name the other value of the changed pair."""
    q = {c.q.qid: c.q for c in cases}
    jobs: dict[tuple[str, str], Context] = {}
    for by in ctx.values():
        for i in ids:
            jobs.setdefault((i, by[i].text), by[i])
    keys = list(jobs)
    out = engine.chat([messages(q[i], jobs[i, t], prompts) for i, t in keys], max_new=max_new)
    said = dict(zip(keys, out))
    right: dict[str, dict[str, bool]] = defaultdict(dict)
    text: dict[str, dict[str, str]] = defaultdict(dict)
    other: dict[str, dict[str, bool]] = defaultdict(dict)
    for d, by in ctx.items():
        for i in ids:
            r = said[i, by[i].text]
            right[d][i], text[d][i], other[d][i] = bool(ts.right(q[i], r)), r.rsplit("</think>", 1)[-1].strip()[:160], says_other_value(q[i], r)
    return dict(right), dict(text), dict(other)


def finite(v: float) -> float | str:
    """For JSON: "inf" (hide nothing) and "-inf" (hide every mark) stay apart; float() reads both back."""
    return round(float(v), 3) if math.isfinite(v) else str(float(v))
