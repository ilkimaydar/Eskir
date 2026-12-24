"""From dialogues to contexts: candidates, pair tests, thresholds, hiding, and what the contexts then hold.

Uses the evaluation harness `memeval` for data, retrieval, context building and evidence labels.
"""
from __future__ import annotations

import hashlib
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from memeval.answer import Context, build_context, day
from memeval.embed import Cached
from memeval.methods import Shared, build
from memeval.schema import Dialogue, Memory, Question
from memeval.scoring import contains, context_flags, evidence_values
from memeval.stats import paired_bootstrap

from .judge import Judge, Pair
from .limit import critical_score, cross_thresholds, loss_allowed
from .pairs import history_pairs, question_pairs, write_tests
from .reader import State
from .rules import differ, keeps_all, rule_scores, sentences

Values = dict[str, tuple[set[str], tuple[str, ...]]]
Log = Callable[[str], None]
ROLES = ("current", "superseded", "same_age")         # needed statements, outdated ones, others of the same history and age


@dataclass
class Case:
    """One question with its candidates, its labelled statements and all that the tests need."""
    q: Question
    units: list[Memory]                                  # candidates, best first
    rows: np.ndarray                                     # their places in the store (0 = oldest)
    said: np.ndarray
    X: np.ndarray
    qx: np.ndarray
    size: int                                            # statements in the store
    store_tests: int                                     # comparisons of a store that closes facts on arrival, whole history
    ev: Values
    labelled: dict[str, list[tuple[str, int, Memory]]] = field(default_factory=dict)      # role -> (turn, row, statement);
    # role "same_age": the first entry names the needed statement to which the other one was matched
    later: dict[int, int] = field(default_factory=dict)                                   # row -> statements said later
    ask: list[tuple[int, int]] = field(default_factory=list)                              # (older, newer) candidate positions
    arrive: dict[int, list[tuple[Memory, float]]] = field(default_factory=dict)           # row -> (newer statement, similarity)
    score: dict[str, np.ndarray] = field(default_factory=dict)                            # per candidate position
    each: dict[str, dict[int, list[float]]] = field(default_factory=dict)                 # per row: every comparison on arrival

    def best(self, name: str, row: int) -> float:
        """Highest score over the comparisons that a stored statement went through."""
        return max(self.each[name].get(row, []), default=-math.inf)

    def groups(self, role: str = "current") -> list[list[int]]:
        """Candidate positions that show the labelled statements of a role. If the role has a literal value, one
        statement of the value is enough (one group); otherwise every statement is a group of its own."""
        at = {r: p for p, r in enumerate(self.rows.tolist())}
        per: dict[str, list[int]] = defaultdict(list)
        for t, r, _ in self.labelled.get(role, []):
            if r in at:
                per[t].append(at[r])
        g = [sorted(v) for v in per.values()]
        return [sorted({p for v in g for p in v})] if self.ev[role][1] and g else g

    def places(self, *roles: str) -> set[int]:
        return {r for role in roles for _, r, _ in self.labelled.get(role, [])}


def make_cases(D: Mapping[str, Dialogue], Q: Sequence[Question], embed: Cached, k: int = 30, depth: int = 20, near: int = 10,
               partners: int = 3, unit_tokens: int = 200, speakers: tuple[str, ...] | None = None, full_history: bool = False,
               labelled_only: bool = False, same_age: int = 0, others: Sequence[str] = (), log: Log = print) -> tuple[list[Case], dict[str, dict[str, list[Memory]]]]:
    """Candidates of every question (fusion of similarity and BM25) and the pairs to test. `full_history=True` gives the
    store everything that was ever said, also after the asked time. `labelled_only=True` lists the comparisons on arrival
    for the labelled statements only: enough to count what is lost and what is hidden, not enough to build contexts.
    A repetition of a statement word for word is not compared with its earlier copy.
    `same_age`: so many other statements are drawn for each needed one, from the nearest 5 percent of the places and outside
    the sessions with labelled evidence. `others`: rankings of further methods of the harness."""
    sh = Shared(embed, 100, unit_tokens, speakers)
    groups: dict[tuple[str, int], list[Question]] = defaultdict(list)
    for q in Q:
        groups[(q.did, len(D[q.did].upto(None if full_history else q.asked_at)))].append(q)
    t = time.time()
    n_new = embed.warm([m.text for did, n in groups for m in sh.units(D[did].sessions[:n], "turn")], log=log)
    embed.warm([q.text for q in Q], "query")
    t1 = time.time() - t
    cases: list[Case] = []
    more: dict[str, dict[str, list[Memory]]] = {m: {} for m in others}
    for (did, n), qs in groups.items():
        ss = D[did].sessions[:n]
        base = build("hybrid", sh)
        base.ingest(ss)
        ix = base.ix
        total = history_pairs(ix.said, near)
        rest = {m: build(m, sh) for m in others}
        for m in rest.values():
            m.ingest(ss)
        text = {x.tid: x.text for s in ss for x in s.turns}
        by_turn: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(ix.items):
            for x in m.tids:
                by_turn[x].append(i)
        for q in qs:
            rows = np.array([i for i, _ in base.hybrid(q.text, None)[:k]], int)
            ev = evidence_values(q, {e.tid: text[e.tid] for e in q.evidence if e.tid in text})
            c = Case(q, [ix.items[i] for i in rows], rows, ix.said[rows], ix.X[rows], embed([q.text], "query")[0], len(ix), total, ev)
            for role in ("current", "superseded"):
                ids, vals = ev[role]
                c.labelled[role] = [(x, i, ix.items[i]) for x in sorted(ids) for i in by_turn.get(x, [])
                                    if not vals or any(contains(ix.items[i].text, v) for v in vals)]
            own = {i for s in ss if any(e.tid == x.tid for x in s.turns for e in q.evidence) for x in s.turns for i in by_turn.get(x.tid, [])}
            c.labelled["same_age"] = _matched(c, ix.items, own, same_age)
            c.ask = question_pairs(c.X, c.qx, c.said, depth, partners)
            want = c.places(*ROLES) | (set() if labelled_only else set(rows[:depth].tolist()))
            hit = write_tests(ix.X, ix.said, np.array(sorted(want), int), near)
            c.arrive = {r: [(ix.items[j], float(ix.X[j] @ ix.X[r])) for j in js if ix.items[j].text != ix.items[r].text] for r, js in hit.items()}
            c.later = {r: int((ix.said > ix.said[r]).sum()) for r in want | set(rows.tolist())}
            cases.append(c)
            for name, m in rest.items():
                more[name][q.qid] = m.retrieve(q.text, q.asked_at, 100)
    log(f"{len(cases)} questions, {len(groups)} stores, {n_new} new texts embedded in {t1:.0f} s, candidates and pairs in {time.time() - t - t1:.0f} s; "
        f"{sum(len(c.ask) for c in cases)} comparisons at question time, {sum(len(v) for c in cases for v in c.arrive.values())} on arrival that concern them")
    return cases, more


def _matched(c: Case, items: Sequence[Memory], own: set[int], n: int) -> list[tuple[str, int, Memory]]:
    """`n` statements of nearly the same age for every needed one, none from a session with labelled evidence."""
    out: list[tuple[str, int, Memory]] = []
    used = set(own)
    for _, r, m in c.labelled["current"] if n else []:
        w = max(20, round(0.05 * len(items)))
        free = [i for i in range(max(0, r - w), min(len(items), r + w + 1)) if i not in used]
        o = sorted(free, key=lambda i: hashlib.sha256(f"{c.q.qid}|{r}|{i}".encode()).hexdigest())[:n]
        used |= set(o)
        out += [(m.mid, i, items[i]) for i in o]
    return out


def note(m: Memory) -> str:
    return f"{m.speaker}: {m.text}" if m.speaker.lower() in ("user", "assistant") else m.text


def _spread(c: Case, name: str, depth: int) -> None:
    c.score[name] = np.array([c.best(name, int(r)) for r in c.rows[:depth]], float)


def score_with_model(cases: Sequence[Case], judge: Judge, depth: int, moment: str, labelled_only: bool = False, gate: float = -1.0,
                     same_age: int = 10**9) -> dict[str, Any]:
    """The highest log-odds over the comparisons of each older statement. moment = "ask": with the question, among the
    candidates; "arrive": without it, as a store tests new statements. Pairs less similar than `gate` are taken as "no".
    `same_age`: at most so many matched statements per needed one are tested on arrival."""
    pairs: list[Pair] = []
    where: list[tuple[int, ...]] = []
    skipped = 0
    for n, c in enumerate(cases):
        asked, marked = day(c.q.asked_at), c.places("current", "superseded")
        few: dict[str, int] = defaultdict(int)
        out = set()                                                    # matched statements beyond the number that is wanted
        for t, r, _ in c.labelled.get("same_age", []):
            few[t] += 1
            (marked if few[t] <= same_age else out).add(r)
        if moment == "ask":
            for i, j in c.ask:
                if labelled_only and int(c.rows[i]) not in marked:
                    continue
                if float(c.X[i] @ c.X[j]) < gate:
                    skipped += 1
                    continue
                o, w = c.units[i], c.units[j]
                pairs.append(Pair(note(o), day(o.said_at), note(w), day(w.said_at), c.q.text, asked))
                where.append((n, i))
        elif moment == "arrive":
            known = {int(r): u for r, u in zip(c.rows, c.units)} | {r: m for v in c.labelled.values() for _, r, m in v}
            c.each["arrive"] = {r: [] for r in marked}
            for r, tests in c.arrive.items():
                if (labelled_only and r not in marked) or r in out - marked:
                    continue
                c.each["arrive"][r] = [-math.inf] * len(tests)
                for x, (w, s) in enumerate(tests):
                    if s < gate:
                        skipped += 1
                        continue
                    pairs.append(Pair(note(known[r]), day(known[r].said_at), note(w), day(w.said_at)))
                    where.append((n, r, x))
        else:
            raise KeyError(moment)
    t = time.time()
    v = judge.score(pairs) if pairs else np.zeros(0)
    if moment == "ask":
        for c in cases:
            c.score["ask"] = np.full(depth, -math.inf)
        for (n, i), z in zip(where, v):
            cases[n].score["ask"][i] = max(cases[n].score["ask"][i], float(z))
    else:
        for (n, r, x), z in zip(where, v):
            cases[n].each["arrive"][r][x] = float(z)
        for c in cases:
            _spread(c, "arrive", depth)
    return {"moment": moment, "comparisons": len(pairs), "taken as no by the gate": skipped, "per_question": round(len(pairs) / max(1, len(cases)), 2),
            "seconds": round(time.time() - t, 1), "says_yes": round(float((v > 0).mean()), 4) if len(v) else None}


def score_without_model(cases: Sequence[Case], embed: Cached, depth: int, labelled_only: bool = False) -> None:
    """Rules. At question time: "rule_ask" (sentences closest to the question, different number or name). On arrival:
    "similarity" (cosine) and "rule_arrive" (most similar pair of sentences with a different number or name).
    With the ending "+list" the same scores are silent for questions that a list of words marks as questions about the
    past, a change, a sum or an order."""
    S: dict[str, list[str]] = {}
    for c in cases:
        for u in c.units:
            S.setdefault(u.text, sentences(u.text))
        for r, tests in c.arrive.items():
            if not labelled_only or r in c.places(*ROLES):
                for w, _ in tests:
                    S.setdefault(w.text, sentences(w.text))
        for v in c.labelled.values():
            for _, _, m in v:
                S.setdefault(m.text, sentences(m.text))
    embed.warm([s for v in S.values() for s in v])
    for c in cases:
        ss = [S[u.text] for u in c.units]
        c.score["rule_ask"], c.score["rule_free"] = rule_scores(c.qx, ss, [embed(s) for s in ss], c.said, depth)
        text = {int(r): u.text for r, u in zip(c.rows, c.units)} | {r: m.text for v in c.labelled.values() for _, r, m in v}
        marked = c.places(*ROLES)
        c.each["similarity"] = {r: [] for r in marked} | {r: [s for _, s in tests] for r, tests in c.arrive.items()}
        c.each["rule_arrive"] = {r: [] for r in marked}
        for r, tests in c.arrive.items():
            if labelled_only and r not in marked:
                continue
            a = S[text[r]]
            A, v = embed(a), []
            for w, _ in tests:
                b = S[w.text]
                M = A @ embed(b).T
                i, j = np.unravel_index(int(np.argmax(M)), M.shape)
                v.append(float(M[i, j]) if differ(a[i], b[j]) else 0.0)
            c.each["rule_arrive"][r] = v
        for name in ("similarity", "rule_arrive"):
            _spread(c, name, depth)
    present = {c.q.qid: not keeps_all(c.q.text) for c in cases}
    for name in ("rule_ask", "rule_free", "rule_arrive", "similarity"):
        route(cases, name, present, name + "+list")


def route(cases: Sequence[Case], name: str, present: Mapping[str, bool], out: str) -> None:
    """The same scores, but nothing is hidden for questions that the router does not take for questions about the present.
    For the tests made on arrival this is a store that marks old statements, keeps them, and shows them if the question
    looks back."""
    for c in cases:
        c.score[out] = c.score[name].copy() if present[c.q.qid] else np.full(len(c.score[name]), -math.inf)


def context(c: Case, hidden: set[int], k: int, budget: int) -> Context:
    return build_context([u for i, u in enumerate(c.units) if i not in hidden], budget, k)


def shown(c: Case, ctx: Context) -> list[int]:
    ids = {u.mid for u in ctx.used}
    return [i for i, u in enumerate(c.units) if u.mid in ids]


def hide_above(c: Case, name: str, limit: float) -> set[int]:
    return {i for i, v in enumerate(c.score[name]) if v > limit}


def state(c: Case, ctx: Context) -> State:
    f = context_flags(c.q, ctx, c.ev)
    return f["all_current"], f["has_superseded"]


def critical(cases: Sequence[Case], plain: Mapping[str, Context], name: str) -> dict[str, float | None]:
    return {c.q.qid: critical_score(c.groups(), c.score[name], shown(c, plain[c.q.qid])) if c.q.answerable else None for c in cases}


def limits(cases: Sequence[Case], plain: Mapping[str, Context], name: str, fold: Mapping[str, int], alpha: float) -> dict[int, float]:
    """Calibrated threshold of every fold. Clusters, not questions, are kept apart."""
    return cross_thresholds(critical(cases, plain, name), {c.q.qid: fold[c.q.cluster] for c in cases}, alpha)


def _present(c: Case, vis: set[int]) -> set[int]:
    return {n for n, g in enumerate(c.groups()) if vis & set(g)}


def measure(cases: Sequence[Case], plain: Mapping[str, Context], ctx: Mapping[str, Context]) -> dict[str, Any]:
    """Loss, removal and exposure of a filter, from labels alone, after the list was filled up again."""
    lost, freed, seen, ch = [], [], [], 0
    for c in cases:
        p, x = plain[c.q.qid], ctx[c.q.qid]
        a, b = state(c, p), state(c, x)
        ch += p.text != x.text
        fa = _present(c, set(shown(c, p)))
        if fa and c.q.answerable:
            lost.append(len(fa - _present(c, set(shown(c, x)))) > 0)
        if a[1]:
            freed.append(not b[1])
        if c.ev["superseded"][0]:
            seen.append(b[1])
    n = len(lost)
    return {"questions": len(cases), "changed": ch, "loss": round(float(np.mean(lost)), 4) if n else None, "n_loss": n,
            "removal": round(float(np.mean(freed)), 4) if freed else None, "n_removal": len(freed),
            "outdated_shown": round(float(np.mean(seen)), 4) if seen else None}


def _pairs_of_scores(cases: Sequence[Case], plain: Mapping[str, Context], name: str) -> tuple[dict[str, float], dict[str, float]]:
    """(critical score of the needed evidence, score of the outdated statement) of every question where they are shown."""
    z = {q: v for q, v in critical(cases, plain, name).items() if v is not None}
    o = {}
    for c in cases:
        vis, s = set(shown(c, plain[c.q.qid])), c.score[name]
        g = {i for x in c.groups("superseded") for i in x} & vis
        if g:
            o[c.q.qid] = min(float(s[i]) if i < len(s) else -math.inf for i in g)
    return z, o


def limits_from_scores(cases: Sequence[Case], plain: Mapping[str, Context], name: str, fold: Mapping[str, int], alpha: float,
                       freed_from: Sequence[Case] | None = None, calibrated: dict[int, float] | None = None) -> dict[str, Any]:
    """Loss and removal of the calibrated filter before the list is filled up again: needs only the scores of the
    labelled statements, no contexts and no answers. `freed_from`: questions that count for removal (default: the same);
    `calibrated`: thresholds per fold that were set elsewhere, for example on shorter histories."""
    z, o = _pairs_of_scores(cases, plain, name)[0], _pairs_of_scores(freed_from if freed_from is not None else cases, plain, name)[1]
    by = {c.q.qid: fold[c.q.cluster] for c in [*cases, *(freed_from or [])]}
    th = calibrated if calibrated is not None else cross_thresholds(z, by, alpha)
    lost, freed = [z[q] > th[by[q]] for q in z], [o[q] > th[by[q]] for q in o]
    n = len(lost)
    out = {"loss": round(float(np.mean(lost)), 4) if n else None, "n_loss": n, "removal": round(float(np.mean(freed)), 4) if freed else None, "n_removal": len(freed),
           "thresholds": [round(v, 4) if math.isfinite(v) else str(v) for v in th.values()]}
    return dict(out, verdict=verdict_limit(out, alpha))


def removal_curve(cases: Sequence[Case], plain: Mapping[str, Context], name: str, freed_from: Sequence[Case] | None = None) -> list[tuple[float, float]]:
    """(loss, removal) for every threshold, before the list is filled up again: the trade-off curve of a score."""
    z, o = _pairs_of_scores(cases, plain, name)[0], _pairs_of_scores(freed_from if freed_from is not None else cases, plain, name)[1]
    Z, O = np.array(list(z.values()), float), np.array(list(o.values()), float)
    if not len(Z) or not len(O):
        return [(0.0, 0.0)]
    return [(0.0, 0.0)] + [(float((Z >= t).mean()), float((O >= t).mean())) for t in np.unique(np.concatenate([Z, O]))[::-1] if t > -math.inf]


def removal_at(curve: Sequence[tuple[float, float]], loss: float) -> float:
    return max((r for x, r in curve if x <= loss + 1e-12), default=0.0)


def closed_on_arrival(cases: Sequence[Case], name: str, limit: float, role: str = "current") -> list[dict[str, Any]]:
    """Every labelled statement of the stores, retrieved or not: relative age, later statements, comparisons, alarms, and
    whether the store would have closed it. Matched statements that the test was not asked about are left out."""
    out = []
    for c in cases:
        if not c.q.answerable:
            continue
        for t, r, m in c.labelled.get(role, []):
            v = c.each[name].get(r)
            if v is not None:
                out.append({"id": f"{c.q.qid}|{m.mid}", "match": f"{c.q.qid}|{t}", "qid": c.q.qid, "age": (c.size - c.later[r]) / c.size, "size": c.size,
                            "later": c.later[r], "tests": len(v), "alarms": sum(x > limit for x in v), "score": max(v, default=-math.inf), "closed": any(x > limit for x in v)})
    return out


def hidden_when_asked(cases: Sequence[Case], plain: Mapping[str, Context], name: str, limit: float) -> list[dict[str, Any]]:
    """The same for question time: only needed statements that the plain list shows can be hidden."""
    out = []
    for c in cases:
        if not c.q.answerable:
            continue
        vis, s = set(shown(c, plain[c.q.qid])), c.score[name]
        for p in sorted({i for g in c.groups() for i in g} & vis):
            v = float(s[p]) if p < len(s) else -math.inf
            r = int(c.rows[p])
            out.append({"id": f"{c.q.qid}|{c.units[p].mid}", "qid": c.q.qid, "age": (c.size - c.later[r]) / c.size, "size": c.size, "later": c.later[r],
                        "tests": sum(i == p for i, _ in c.ask), "score": v, "closed": v > limit})
    return out


def oldest_needed(c: Case) -> float:
    """Relative age of the oldest statement that the question needs: 0 = start of the history, 1 = its end."""
    return min((c.size - c.later[r]) / c.size for _, r, _ in c.labelled["current"])


def compare_removal(cases: Sequence[Case], plain: Mapping[str, Context], a: str, b: str, loss: float, freed_from: Sequence[Case] | None = None,
                    n_boot: int = 10000, seed: int = 20261223) -> dict[str, Any]:
    """Outdated statements hidden by score `a` minus those hidden by score `b`, each at its own best threshold with at most
    `loss` lost evidence; interval from resampled questions."""
    side = []
    qs = sorted({c.q.qid for c in [*cases, *(freed_from or [])]})
    at = {q: n for n, q in enumerate(qs)}
    for name in (a, b):
        z, o = _pairs_of_scores(cases, plain, name)[0], _pairs_of_scores(freed_from if freed_from is not None else cases, plain, name)[1]
        zi, zv = np.array([at[q] for q in z], int), np.array(list(z.values()), float)
        k = np.argsort(-zv, kind="stable")
        side.append((zi[k], zv[k], np.array([at[q] for q in o], int), np.array(list(o.values()), float)))

    def removal(s: tuple[np.ndarray, ...], w: np.ndarray) -> float:
        zi, zv, oi, ov = s
        cum = np.cumsum(w[zi])
        over = np.flatnonzero(cum > loss * cum[-1] + 1e-9)
        cut = zv[over[0]] if len(over) else -math.inf                # nothing at or above the score that breaks the limit
        return float((w[oi] * (ov > cut)).sum() / max(w[oi].sum(), 1e-9))

    if not all(len(s[0]) and len(s[2]) for s in side):
        return {"n": 0}
    one = np.ones(len(qs))
    ra, rb = removal(side[0], one), removal(side[1], one)
    rng = np.random.default_rng(seed)
    d = [removal(side[0], w) - removal(side[1], w) for w in (np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs)).astype(float) for _ in range(n_boot))]
    return {"n": len(side[0][2]), "n_loss": len(side[0][0]), a: round(ra, 4), b: round(rb, 4), "difference": round(ra - rb, 4), "ci": [round(float(np.quantile(d, u)), 4) for u in (0.025, 0.975)]}


def compare_answers(rows: Sequence[dict[str, Any]], method: str, reference: str, kind: Mapping[str, str], field_of: Callable[[dict[str, Any]], bool],
                    n_boot: int = 10000) -> dict[str, dict[str, float]]:
    """Difference of accuracy between two methods for every kind of question, with a cluster bootstrap."""
    a = {r["qid"]: r for r in rows if r["method"] == method}
    b = {r["qid"]: r for r in rows if r["method"] == reference}
    out = {}
    for k in sorted(set(kind.values())) + ["all"]:
        ids = [q for q in a if q in b and (k == "all" or kind.get(q) == k)]
        if ids:
            r = paired_bootstrap([float(field_of(a[q])) for q in ids], [float(field_of(b[q])) for q in ids], [a[q]["cluster"] for q in ids], n_boot)
            out[k] = {"n": len(ids), "method": round(float(np.mean([field_of(a[q]) for q in ids])), 4),
                      "reference": round(float(np.mean([field_of(b[q]) for q in ids])), 4),
                      "diff": round(r["diff"], 4), "lo": round(r["lo"], 4), "hi": round(r["hi"], 4), "p": round(r["p"], 4)}
    return out


def kind_of(q: Question) -> str:
    """past: the right value was replaced later on, or the source marks the question as one about the past; present: asks
    for the newest value of something that had an older one; other: all the rest."""
    if not q.answerable:
        return "no answer"
    if q.future_values or q.ids("future") or q.qtype.endswith("past"):
        return "past"
    return "present" if q.ids("superseded") else "other"


def verdict_limit(m: Mapping[str, Any], alpha: float) -> str:
    return "n/a" if m["loss"] is None else "PASS" if m["loss"] <= loss_allowed(alpha, m["n_loss"]) else "FAIL"
