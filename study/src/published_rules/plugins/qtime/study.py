"""From dialogues to contexts: candidates, pair tests, thresholds, hiding, and what the contexts then hold.

Uses the evaluation harness `memeval` for data, retrieval, context building and evidence labels.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from memeval.answer import Context, Ranking, build_context, day
from memeval.embed import Cached
from memeval.index import rrf, top
from memeval.schema import Dialogue, Evidence, Memory, Question
from memeval.scoring import contains, context_flags, evidence_values
from memeval.text import words
from memeval.units import turn_units

from .judge import Judge, Pair
from .limit import critical_score, cross_thresholds, loss_allowed
from .pairs import history_pairs, question_pairs, write_tests

Values = dict[str, tuple[set[str], tuple[str, ...]]]
Log = Callable[[str], None]
State = tuple[bool, bool]                            # what a context shows: (all that is needed, something outdated)
ROLES = ("current", "superseded")                     # needed statements, outdated ones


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
    labelled: dict[str, list[tuple[str, int, Memory]]] = field(default_factory=dict)      # role -> (turn, row, statement)
    later: dict[int, int] = field(default_factory=dict)                                   # row -> statements said later
    ask: list[tuple[int, int, int]] = field(default_factory=list)                         # (older, newer candidate position, rank)
    arrive: dict[int, list[tuple[Memory, float, int]]] = field(default_factory=dict)      # row -> (newer statement, similarity, rank)
    each: dict[str, dict[int, list[tuple[int, float]]]] = field(default_factory=dict)     # test -> older statement (row of the store
    # for tests on arrival, candidate position for tests when asked) -> (rank, score) of every comparison
    routed: dict[str, tuple[str, bool]] = field(default_factory=dict)                     # name -> (test, hiding is allowed for this question)
    tests: int = 10**9                                                                    # comparisons up to this rank count
    score: dict[str, np.ndarray] = field(default_factory=dict)                            # per candidate position, see use_tests

    def scores(self, name: str, older: int) -> list[float]:
        return [v for k, v in self.each[name].get(older, []) if k <= self.tests]

    def best(self, name: str, older: int) -> float:
        """Highest score over the comparisons that an older statement went through."""
        return max(self.scores(name, older), default=-math.inf)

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


class PrefixBM25:
    """BM25 of the harness for every prefix of one log: `scores(q, n)` equals BM25(docs[:n]).scores(q), without building an
    index for every time at which a question is asked."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        size = np.zeros(len(docs))
        for i, d in enumerate(docs):
            tf: dict[str, int] = defaultdict(int)
            for w in words(d):
                tf[w] += 1
            size[i] = sum(tf.values())
            for w, c in tf.items():
                post[w].append((i, c))
        self.size, self.total = size, np.concatenate([[0.0], np.cumsum(size)])
        self.post = {w: (np.array([i for i, _ in v], np.int64), np.array([c for _, c in v], float)) for w, v in post.items()}

    def scores(self, query: str, n: int) -> np.ndarray:
        s = np.zeros(n)
        if n == 0:
            return s
        norm = self.k1 * (1 - self.b + self.b * self.size[:n] / max(self.total[n] / n, 1e-9))
        for w in words(query):
            if w in self.post:
                ids, tf = self.post[w]
                m = int(np.searchsorted(ids, n))
                if m:
                    i, t = ids[:m], tf[:m]
                    s[i] += np.log(1 + (n - m + 0.5) / (m + 0.5)) * t * (self.k1 + 1) / (t + norm[i])
        return s


def make_cases(D: Mapping[str, Dialogue], Q: Sequence[Question], embed: Cached, k: int = 30, depth: int = 20, near: int = 10,
               partners: int = 3, unit_tokens: int = 200, speakers: tuple[str, ...] | None = None, labelled_only: bool = False, log: Log = print, n_cand: int = 100) -> tuple[list[Case], dict[str, Any]]:
    """Candidates of every question (fusion of similarity and BM25 over the notes said up to the asked time) and the pairs to
    test. `labelled_only=True` lists the comparisons on arrival for the labelled statements only: enough to count what is lost
    and what is hidden, not enough to build contexts. A repetition of a statement word for word is not compared with its
    earlier copy. Second value: counts for the log."""
    by_did: dict[str, list[Question]] = defaultdict(list)
    for q in Q:
        by_did[q.did].append(q)
    t = time.time()
    units = {did: turn_units(D[did].upto(max(q.asked_at for q in qs)), unit_tokens, speakers) for did, qs in by_did.items()}
    n_new = embed.warm([m.text for v in units.values() for m in v], log=log)
    embed.warm([q.text for q in Q], "query")
    t1 = time.time() - t
    cases: list[Case] = []
    for did, qs in by_did.items():
        items = units[did]
        said = np.array([m.said_at.timestamp() for m in items], float)
        X = embed([m.text for m in items]) if items else np.zeros((0, embed.dim), np.float32)
        bm = PrefixBM25([m.text for m in items])
        text = {x.tid: x.text for s in D[did].sessions for x in s.turns}
        by_turn: dict[str, list[int]] = defaultdict(list)
        for i, m in enumerate(items):
            for x in m.tids:
                by_turn[x].append(i)
        mine: list[tuple[Case, set[int]]] = []
        for q in qs:
            n = int(np.searchsorted(said, q.asked_at.timestamp(), side="right"))         # what was said up to the asked time
            qx = embed([q.text], "query")[0]
            rows = np.array([i for i, _ in rrf([top(X[:n] @ qx, n_cand), top(bm.scores(q.text, n), n_cand, positive=True)])[:k]], int)
            ev = evidence_values(q, {e.tid: text[e.tid] for e in q.evidence if e.tid in text})
            c = Case(q, [items[i] for i in rows], rows, said[rows], X[rows], qx, n, history_pairs(said[:n], near), ev)
            for role in ("current", "superseded"):
                ids, vals = ev[role]
                c.labelled[role] = [(x, i, items[i]) for x in sorted(ids) for i in by_turn.get(x, [])
                                    if i < n and (not vals or any(contains(items[i].text, v) for v in vals))]
            c.ask = question_pairs(c.X, c.qx, c.said, depth, partners)
            want = c.places(*ROLES) | (set() if labelled_only else set(rows[:depth].tolist()))
            c.later = {r: int((said[:n] > said[r]).sum()) for r in want | set(rows.tolist())}
            mine.append((c, want))
        # which earlier notes a new note is compared with does not depend on what comes after it: one pass serves every asked time
        hit = write_tests(X, said, np.array(sorted(set().union(*(w for _, w in mine))), int), near)
        for c, want in mine:
            c.arrive = {r: [(items[j], float(X[j] @ X[r]), rank) for j, rank in hit[r] if j < c.size and items[j].text != items[r].text] for r in sorted(want) if r in hit}
            c.arrive = {r: v for r, v in c.arrive.items() if v}
            cases.append(c)
    at = {q.qid: n for n, q in enumerate(Q)}
    cases.sort(key=lambda c: at[c.q.qid])
    info = {"questions": len(cases), "stores": len(by_did), "comparisons when asked": sum(len(c.ask) for c in cases), "comparisons on arrival": sum(len(v) for c in cases for v in c.arrive.values())}
    log(f"{info}, {n_new} new texts embedded in {t1:.0f} s, candidates and pairs in {time.time() - t - t1:.0f} s")
    return cases, info


def note(m: Memory) -> str:
    return f"{m.speaker}: {m.text}" if m.speaker.lower() in ("user", "assistant") else m.text


def use_tests(cases: Sequence[Case], depth: int, tests: int = 10**9) -> None:
    """Sets how many comparisons per older statement count (those of rank 1 to `tests`) and works out all scores anew: the
    highest value over these comparisons, -infinity for a statement that met none or that the router keeps open."""
    for c in cases:
        c.tests = tests
        for name in c.each:
            c.score[name] = np.array([c.best(name, i if name == "ask" else int(r)) for i, r in enumerate(c.rows[:depth])], float)
        for out, (name, allowed) in c.routed.items():
            if name in c.score:
                c.score[out] = c.score[name].copy() if allowed else np.full(len(c.score[name]), -math.inf)


def route(cases: Sequence[Case], name: str, present: Mapping[str, bool], out: str) -> None:
    """The same scores, but nothing is hidden for questions that the router does not take for questions about the present.
    For the tests made on arrival this is a store that marks old statements, keeps them, and shows them if the question
    looks back."""
    for c in cases:
        c.routed[out] = (name, bool(present[c.q.qid]))
        c.score[out] = c.score[name].copy() if present[c.q.qid] else np.full(len(c.score[name]), -math.inf)


def score_with_model(cases: Sequence[Case], judge: Judge, depth: int, moment: str, labelled_only: bool = False, gate: float = -1.0,
                     tests: int = 10**9) -> dict[str, Any]:
    """The log-odds of every comparison. moment = "ask": with the question, among the candidates; "arrive": without it, as
    a store tests new statements. Pairs less similar than `gate` are taken as "no", pairs of a rank above `tests` are left
    out."""
    pairs: list[Pair] = []
    where: list[tuple[int, int, int]] = []
    skipped = 0
    for n, c in enumerate(cases):
        asked, marked = day(c.q.asked_at), c.places(*ROLES)
        got: dict[int, list[tuple[int, float]]] = {}
        c.each[moment] = got
        if moment == "ask":
            for i, j, k in c.ask:
                if (labelled_only and int(c.rows[i]) not in marked) or k > tests:
                    continue
                got.setdefault(i, []).append((k, -math.inf))
                if float(c.X[i] @ c.X[j]) < gate:
                    skipped += 1
                    continue
                o, w = c.units[i], c.units[j]
                pairs.append(Pair(note(o), day(o.said_at), note(w), day(w.said_at), c.q.text, asked))
                where.append((n, i, len(got[i]) - 1))
        elif moment == "arrive":
            known = {int(r): u for r, u in zip(c.rows, c.units)} | {r: m for v in c.labelled.values() for _, r, m in v}
            got.update({r: [] for r in marked})
            for r, met in c.arrive.items():
                if labelled_only and r not in marked:
                    continue
                for w, sim, k in met:
                    if k > tests:
                        continue
                    got.setdefault(r, []).append((k, -math.inf))
                    if sim < gate:
                        skipped += 1
                        continue
                    pairs.append(Pair(note(known[r]), day(known[r].said_at), note(w), day(w.said_at)))
                    where.append((n, r, len(got[r]) - 1))
        else:
            raise KeyError(moment)
    t = time.time()
    v = judge.score(pairs) if pairs else np.zeros(0)
    for (n, key, x), z in zip(where, v):
        met = cases[n].each[moment][key]
        met[x] = (met[x][0], round(float(z), 3))                              # rounded here, so that stored rows give the same cuts
    for c in cases:
        use_tests([c], depth, c.tests)
    return {"moment": moment, "comparisons": len(pairs), "taken as no by the gate": skipped, "per_question": round(len(pairs) / max(1, len(cases)), 2),
            "seconds": round(time.time() - t, 1), "says_yes": round(float((v > 0).mean()), 4) if len(v) else None}


def context(c: Case, hidden: set[int], k: int, budget: int) -> Context:
    """Without the hidden candidates. What the unfiltered context shows and is not hidden stays; the room is filled in rank order."""
    return build_context(Ranking(c.units, hidden), budget, k)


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


def limits(cases: Sequence[Case], plain: Mapping[str, Context], name: str, fold: Mapping[str, int], alpha: float, confidence: float | None = None) -> dict[int, float]:
    """Calibrated threshold of every fold. Clusters, not questions, are kept apart."""
    return cross_thresholds(critical(cases, plain, name), {c.q.qid: fold[c.q.cluster] for c in cases}, alpha, confidence)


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


def oldest_needed(c: Case) -> float:
    """Relative age of the oldest statement that the question needs: 0 = start of the history, 1 = its end."""
    return min((c.size - c.later[r]) / c.size for _, r, _ in c.labelled["current"])


def kind_of(q: Question) -> str:
    """past: the right value was replaced later on, or the source marks the question as one about the past; present: asks
    for the newest value of something that had an older one; other: all the rest."""
    if not q.answerable:
        return "no answer"
    if q.future_values or q.ids("future") or q.qtype.endswith("past"):
        return "past"
    return "present" if q.ids("superseded") else "other"


def past_version(q: Question, d: Dialogue) -> Question | None:
    """The same changed pair asked for its older value: "As of <a day between the two notes>: ...", asked at the same time as
    `q`. The latest outdated note becomes the needed one; the newer note says something that began to hold later."""
    when = {t.tid: s.when for s in d.sessions for t in s.turns}
    text = {t.tid: t.text for s in d.sessions for t in s.turns}
    old, new = [i for i in q.ids("superseded") if i in when], [i for i in q.ids("current") if i in when]
    if not old or not new or not q.outdated_values:
        return None
    last = max(when[i] for i in old).date()
    gap = (min(when[i] for i in new).date() - last).days
    keep = [i for i in old if when[i].date() == last]
    vals = tuple(v for v in q.outdated_values if any(contains(text[i], v) for i in keep))
    if gap < 2 or not vals:
        return None
    day_ = last + timedelta(days=gap // 2)
    return replace(q, qid=q.qid + "@past", qtype="as-of, past", text=f"As of {day_.day} {day_:%B %Y}: {q.text}", gold=vals[0], gold_aliases=vals, outdated_values=(),
                   future_values=q.gold_aliases or (q.gold,), evidence=tuple(Evidence(i) for i in keep) + tuple(Evidence(i, "future") for i in new))


def verdict_limit(m: Mapping[str, Any], alpha: float) -> str:
    return "n/a" if m["loss"] is None else "PASS" if m["loss"] <= loss_allowed(alpha, m["n_loss"]) else "FAIL"
