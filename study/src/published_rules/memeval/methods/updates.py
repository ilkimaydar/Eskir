"""Stores that change a memory when a fact changes: overwrite (Mem0 1.x), edge invalidation (Graphiti), keyed
supersession. The published rule is kept; what decides that two facts conflict is a shared component (conflicts.py),
so that systems differ only by what they do with the same decision.
"""
from __future__ import annotations

import copy
import datetime as dt
from typing import Any, Generator, Sequence

import numpy as np

from ..conflicts import Call, EdgeAnswer, Op, key_of, norm
from ..index import BM25, rrf, top
from ..schema import Memory, Session
from ..text import words
from .base import Method, register

Steps = Generator[list[Call], list[Any], None]


class Updating(Method):
    """Own mutable store. `steps` yields decision calls session by session, so that a runner can answer the calls of
    many dialogues in one batch; `ingest` answers them one by one with Shared.conflicts."""

    needs = ("facts", "conflicts")
    default_unit = "fact"

    def __init__(self, shared, **kw: Any) -> None:
        super().__init__(shared, **kw)
        self.items: list[Memory] = []
        self.V = np.zeros((256, shared.embed.dim), np.float32)
        self.alive = np.zeros(256, bool)
        self._bm: tuple[int, BM25] | None = None
        self.version = 0
        self.log = {"ADD": 0, "UPDATE": 0, "DELETE": 0, "CLOSE": 0, "DUPLICATE": 0}

    # ---- store ------------------------------------------------------------------------------------------
    def add(self, m: Memory) -> int:
        i = len(self.items)
        if i == len(self.V):
            self.V = np.vstack([self.V, np.zeros_like(self.V)])
            self.alive = np.r_[self.alive, np.zeros_like(self.alive)]
        self.items.append(m)
        self.V[i] = self.sh.embed([m.text])[0]
        self.alive[i] = True
        self.version += 1
        return i

    def put(self, i: int, m: Memory) -> None:
        self.items[i] = m
        self.V[i] = self.sh.embed([m.text])[0]
        self.version += 1

    def kill(self, i: int) -> None:
        self.alive[i] = False
        self.version += 1

    def bm(self) -> BM25:
        if self._bm is None or self._bm[0] != self.version:
            self._bm = (self.version, BM25([m.text if a else "" for m, a in zip(self.items, self.alive)]))
        return self._bm[1]

    def nearest(self, text: str, n: int, kind: str = "passage") -> list[tuple[int, float]]:
        k = len(self.items)
        s = self.V[:k] @ self.sh.embed([text], kind)[0]
        return [(int(i), float(s[i])) for i in top(s, n, self.alive[:k])]

    # ---- write path -------------------------------------------------------------------------------------
    def ingest(self, sessions: Sequence[Session]) -> None:
        g = self.steps(sessions)
        try:
            calls = next(g)
            while True:
                calls = g.send(self.sh.conflicts.answer(calls))
        except StopIteration:
            return

    def steps(self, sessions: Sequence[Session]) -> Steps:
        for s in sessions:
            if self.sessions and s.when < self.sessions[-1].when:
                raise ValueError("sessions must arrive in time order")
            self.sessions.append(s)
            new = self.sh.units([s], self.unit)
            if new:
                yield from self.session(s, [copy.copy(m) for m in new])

    def session(self, s: Session, new: list[Memory]) -> Steps:
        raise NotImplementedError

    def pick(self, ranked: Sequence[tuple[int, float]], k: int) -> list[Memory]:
        out = []
        for i, sc in list(ranked)[:k]:
            m = copy.copy(self.items[i])
            m.score = float(sc)
            out.append(m)
        return out


@register("overwrite_mem0")
class Overwrite(Updating):
    rule = "re-implementation of the rule published in Mem0 (arXiv 2504.19413; code 1.0.0): every new fact is " \
           "compared with its 5 nearest memories; UPDATE replaces the text under the same id, DELETE removes a " \
           "contradicted memory, ADD appends; search is top k by similarity over what is left"
    source = "mem0/memory/main.py at tag v1.0.0 (Apache-2.0)"

    def session(self, s, new):
        old: list[int] = []
        for m in new:
            old += [i for i, _ in self.nearest(m.text, 5) if i not in old]
        ops: list[Op] = (yield [Call("batch", new, [self.items[i] for i in old])])[0]
        for op in ops:
            src = new[op.new] if 0 <= op.new < len(new) else None
            self.log[op.event] = self.log.get(op.event, 0) + 1
            if op.event == "ADD":
                m = copy.copy(src) if src else Memory(f"{s.sid}/x{len(self.items)}", op.text, s.when)
                m.text = op.text
                self.add(m)
            elif op.event == "UPDATE" and self.alive[old[op.old]]:
                i = old[op.old]
                m = copy.copy(self.items[i])
                m.text, m.said_at, m.valid_from = op.text, s.when, src.valid_from if src else s.when
                m.tids = src.tids if src else ()
                m.fact = dict(src.fact) if src else {}
                self.put(i, m)
            elif op.event == "DELETE":
                self.kill(old[op.old])

    def retrieve(self, question, asked_at, k):
        n = len(self.items)
        if n == 0:
            return []
        s = self.V[:n] @ self.sh.embed([question], "query")[0]
        ok = self.alive[:n].copy()
        if self.known_filter:
            ok &= np.array([m.said_at <= self.at(asked_at) for m in self.items])
        return self.pick([(int(i), float(s[i])) for i in top(s, min(k, self.sh.n_cand), ok)], k)


@register("invalidate_graphiti")
class Invalidate(Updating):
    """Parameter asof: "none" = default search of Graphiti (closed edges stay in the ranking and are shown with
    their end date); "valid" = its date filters set to the asked time (valid_at <= t < invalid_at); "bitemporal" =
    the same on what the store believed at t (created_at <= t, closings after t undone)."""

    rule = "re-implementation of the rule published in Zep/Graphiti (arXiv 2501.13956; code 1.0.1): a contradicted " \
           "edge gets invalid_at = valid_at of the new edge and expired_at = time of the write, nothing is deleted; " \
           "search is BM25 + similarity fused with reciprocal ranks (constant 0), facts are shown with both dates"
    source = "graphiti_core/utils/maintenance/edge_operations.py and search/ at version 1.0.1 (Apache-2.0)"

    def session(self, s, new):
        seen: set[tuple[str, str, str]] = set()
        todo: list[Memory] = []
        for m in new:                                        # exact duplicates inside one episode
            k = (norm(m.fact.get("subject", "")), norm(m.fact.get("value", "")), norm(m.text))
            if k not in seen:
                seen.add(k)
                m.show = "interval"
                todo.append(m)
        n0 = len(self.items)                                 # decisions see the store before this episode
        calls, cand = [], []
        for m in todo:
            rel = self._related(m, n0)
            inv = [i for i in self._search(m.text, 10, n0, "passage") if i not in rel]
            cand.append(rel + inv)
            calls.append(Call("edge", [m], [self.items[i] for i in rel + inv], len(rel)))
        ask = [j for j, c in enumerate(calls) if c.old]
        got: list[EdgeAnswer] = (yield [calls[j] for j in ask]) if ask else []
        ans = {j: a for j, a in zip(ask, got)}
        for j, m in enumerate(todo):
            a = ans.get(j, EdgeAnswer())
            if a.duplicates:                                 # the stored edge is kept, the episode is added to it
                i = cand[j][a.duplicates[0]]
                e = self.items[i]
                e.tids = tuple(dict.fromkeys(e.tids + m.tids))
                self.log["DUPLICATE"] += 1
            else:
                i = self.add(m)
                self.log["ADD"] += 1
            self._close(i, [cand[j][x] for x in a.contradicted if cand[j][x] != i], s.when)

    def _related(self, m: Memory, n0: int) -> list[int]:
        """Stored edges between the same two entities (subject and value), at most 10."""
        a, b = norm(m.fact.get("subject", "")), norm(m.fact.get("value", ""))
        if not b:
            return []
        r = [i for i in range(n0) if norm(self.items[i].fact.get("subject", "")) == a
             and norm(self.items[i].fact.get("value", "")) == b]
        return r[-10:]

    def _search(self, text: str, limit: int, n0: int, kind: str, ok: np.ndarray | None = None) -> list[int]:
        if n0 == 0:
            return []
        s = self.V[:n0] @ self.sh.embed([text], kind)[0]
        b = self.bm().scores(text)[:n0]
        n = min(2 * limit, self.sh.n_cand)
        dense = [i for i in top(s, n, ok) if s[i] >= self.p.get("sim_min", -1.0)]
        # Graphiti's rrf adds 1 / (position + 1) with position from 0, that is constant 0 in our notation
        return [i for i, _ in rrf([dense, top(b, n, ok, positive=True)], 0.0)][:limit]

    def _close(self, i: int, contra: list[int], now: dt.datetime) -> None:
        new = self.items[i]
        if new.valid_to is not None and new.known_to is None:
            new.known_to = now
        if new.known_to is None:                             # an older statement told late: the newer one closes it
            for j in sorted(contra, key=lambda j: self.items[j].valid_from or dt.datetime.max):
                c = self.items[j]
                if c.valid_from and new.valid_from and c.valid_from > new.valid_from:
                    new.valid_to, new.known_to = c.valid_from, now
                    self.log["CLOSE"] += 1
                    break
        for j in contra:
            e = self.items[j]
            if (e.valid_to and new.valid_from and e.valid_to <= new.valid_from) or \
               (e.valid_from and new.valid_to and new.valid_to <= e.valid_from):
                continue
            if e.valid_from and new.valid_from and e.valid_from < new.valid_from:
                e.valid_to = new.valid_from
                e.known_to = e.known_to or now
                self.log["CLOSE"] += 1

    def retrieve(self, question, asked_at, k):
        asof, t = self.p.get("asof", "none"), self.at(asked_at)
        view, ok = self.items, np.ones(len(self.items), bool)
        if asof == "valid":
            ok = np.array([m.valid_from <= t and (m.valid_to is None or m.valid_to > t)
                           for m in view], bool)
        elif asof == "bitemporal":
            view = [self._as_known(m, t) for m in view]
            ok = np.array([m.said_at <= t and m.valid_from <= t
                           and (m.valid_to is None or m.valid_to > t) for m in view], bool)
        elif asof != "none":
            raise KeyError(asof)
        if self.known_filter:
            ok &= np.array([m.said_at <= t for m in view], bool)
        r = self._search(question, k, len(view), "query", ok)
        out = []
        for rank, i in enumerate(r):
            m = copy.copy(view[i])
            m.score = 1.0 / (rank + 1)
            out.append(m)
        return out

    @staticmethod
    def _as_known(m: Memory, t: dt.datetime) -> Memory:
        """The edge as the store showed it at time t: a closing written later is not known yet."""
        if m.known_to is not None and m.known_to > t and m.valid_to is not None:
            m = copy.copy(m)
            m.valid_to = None
        return m


@register("keyed_supersession")
class KeyedSupersession(Updating):
    """Parameter asof=True adds what the source describes as supported by its ledger but does not evaluate: the
    rows that were valid and known at the asked time."""

    rule = "re-implementation of the rule published in 'Temporal Validity in Retrieval Memory' (arXiv 2606.26511): " \
           "a fact with the same (subject, relation) and another object closes the active row, no language model " \
           "and no threshold decide; search is top k by similarity over active rows"
    source = "arXiv 2606.26511; the same keyed supersession is the core of arXiv 2610.10265"
    needs = ("facts",)

    slot = staticmethod(key_of)                              # what has one value at a time; None: the fact closes nothing

    def session(self, s, new):
        active = {}
        for i, m in enumerate(self.items):
            if m.valid_to is None and self.slot(m) is not None:
                active[self.slot(m)] = i
        for m in new:
            k = self.slot(m)
            i = active.get(k) if k is not None else None
            if i is not None:
                if norm(m.fact.get("value", "")) == norm(self.items[i].fact.get("value", "")):
                    self.log["DUPLICATE"] += 1
                    continue
                e = self.items[i]
                e.valid_to = max(m.valid_from or s.when, e.valid_from or s.when)
                e.known_to = s.when
                self.log["CLOSE"] += 1
            j = self.add(m)
            self.log["ADD"] += 1
            if k is not None and m.valid_to is None:
                active[k] = j
        return
        yield                                                # a generator without calls

    def retrieve(self, question, asked_at, k):
        n = len(self.items)
        if n == 0:
            return []
        t = self.at(asked_at)
        if self.p.get("asof"):
            view = [Invalidate._as_known(m, t) for m in self.items]
            ok = np.array([m.said_at <= t and m.valid_from <= t
                           and (m.valid_to is None or m.valid_to > t) for m in view], bool)
        else:
            ok = np.array([m.valid_to is None for m in self.items], bool)
            if self.known_filter:
                ok &= np.array([m.said_at <= t for m in self.items], bool)
        s = self.V[:n] @ self.sh.embed([question], "query")[0]
        return self.pick([(int(i), float(s[i])) for i in top(s, min(k, self.sh.n_cand), ok)], k)


# The published list (preset "general_memory" of post-graph-rag) and, beside each relation, the names under which our
# shared fact extraction may write it. The list is theirs, the names are ours.
LISTED = {
    "lives_in": "lives in, resides in, residence, home, home city, home town, hometown, home address, home location, "
                "city of residence, place of residence, current city, current residence, city, living place",
    "works_at": "works at, employed by, employer, current employer, workplace, place of work, work place, company, "
                "current company",
    "role": "role, has role, job, job title, job role, job position, position, occupation, profession, current job, "
            "current role, current position, current job title",
    "cfo": "cfo, has cfo, serves as cfo of, chief financial officer",
    "ceo": "ceo, has ceo, serves as ceo of, chief executive officer",
    "reports_to": "reports to, manager, boss, supervisor, line manager, current manager",
    "prefers": "prefers, preference",
    "current_stage": "current stage, stage, phase, current phase, project stage, project phase",
    "headquartered_in": "headquartered in, headquarters, headquarters location",
}
_LISTED = {" ".join(sorted(set(words(n)))): rel for rel, names in LISTED.items() for n in names.split(",")}


def listed_slot(m: Memory) -> tuple[str, str] | None:
    """(subject, relation) if the attribute of a fact names a relation of the published list, otherwise None. A preference
    keeps the thing preferred in the key, so that a new favourite tea does not end a favourite colour."""
    k = key_of(m)
    if k is None:
        return None
    if k[1] in _LISTED:
        return k[0], _LISTED[k[1]]
    w = set(k[1].split())
    return (k[0], "prefers " + k[1]) if w & {"favorite", "favourite", "preferred"} else None


@register("listed_graphrag")
class Listed(KeyedSupersession):
    rule = "re-implementation of the rule published in post-graph-rag (arXiv 2608.24921; code 27cc51ebff, preset " \
           "general_memory): a list written beforehand names the nine relations that have one value at a time; a new " \
           "fact with such a relation closes the open fact of the same subject and relation, in the order of arrival; " \
           "all other facts are only added; closed facts are left out of the search"
    source = "post_graph_rag_graph_store.py (supersede_functional) and presets.py at commit 27cc51ebff (Apache-2.0)"
    slot = staticmethod(listed_slot)


@register("lifecycle_memfsm")
class Lifecycle(Updating):
    """Parameters: router (default True) and expiry (default True) switch the two question-time parts; near (0.70) is
    the similarity above which two facts are compared; most limits the comparisons of a new fact to its nearest earlier ones
    (not in the original, which compares all above the threshold); asof=True undoes closings that were written after the asked
    time (not in the original)."""

    rule = "re-implementation of the rule published in MemFSM ('Validity Is Not Visibility', EMNLP 2026): a model " \
           "compares two facts of different sessions if their similarity is above 0.70 and the older one of a " \
           "contradicting pair is superseded; a model guesses how long each fact holds and older facts lose weight; " \
           "questions about the past, found by key words or a model, see all facts, other questions only open ones"
    source = "code/eval/eval_longmemeval_fact_fsm.py at commit 4bf1957218 (Apache-2.0)"
    ask_new = 10
    PAST = ("used to", "previously", "before the change", "before switching", "originally was", "formerly", "what was",
            "in the past", "the old")

    @property
    def asks(self) -> bool:                                  # type: ignore[override]
        return bool(self.p.get("router", True))

    def session(self, s, new):
        n0, pairs = len(self.items), []
        if n0:
            S = self.sh.embed([m.text for m in new]) @ self.V[:n0].T
            for j, m in enumerate(new):
                near = [int(i) for i in np.flatnonzero(S[j] > self.p.get("near", 0.70)) if self.items[int(i)].text != m.text]
                if self.p.get("most") and len(near) > self.p["most"]:
                    near = sorted(sorted(near, key=lambda i: (-S[j][i], -i))[:self.p["most"]])
                pairs += [(j, i) for i in near]
        calls = [Call("pair", [new[j]], [self.items[i]]) for j, i in pairs]
        life = [Call("life", [m], []) for m in new] if self.p.get("expiry", True) else []
        ans = (yield calls + life) if calls or life else []
        for j, m in enumerate(new):
            m.fact = dict(m.fact, _days=str(ans[len(calls) + j]) if life else str(10 ** 6))
            self.add(m)
            self.log["ADD"] += 1
        for (j, i), yes in zip(pairs, ans):
            e = self.items[i]
            if yes and e.known_to is None:
                e.valid_to, e.known_to = new[j].said_at, s.when
                self.log["CLOSE"] += 1

    def ask(self, question, asked_at):
        if any(w in question.lower() for w in self.PAST):
            return []
        return [[{"role": "user", "content": self.sh.prompts["memfsm_router"].replace("<<QUESTION>>", question)}]]

    def retrieve(self, question, asked_at, k):
        return self.retrieve_with(question, asked_at, k, ["CURRENT_STATE"])

    def retrieve_with(self, question, asked_at, k, outs):
        n = len(self.items)
        if n == 0:
            return []
        s = self.V[:n] @ self.sh.embed([question], "query")[0]
        t = self.at(asked_at)
        view = [Invalidate._as_known(m, t) for m in self.items] if self.p.get("asof") else self.items
        ok = np.ones(n, bool)
        if self.known_filter or self.p.get("asof"):
            ok = np.array([m.said_at <= t for m in view], bool)
        if outs and "HISTORICAL" not in outs[0].upper():     # a question about the present
            ok &= np.array([m.valid_to is None for m in view], bool)
            age = np.array([max(0, (asked_at - m.said_at).days) / max(1.0, float(m.fact["_days"])) for m in view])
            s = s * np.where(age <= 1.0, 1.0, 1.0 / (1.0 + 0.3 * np.maximum(age - 1.0, 0.0)))
        return self.pick([(int(i), float(s[i])) for i in top(s, min(k, self.sh.n_cand), ok)], k)


def ingest_many(methods: Sequence[Updating], histories: Sequence[Sequence[Session]], decide, log=None) -> int:
    """Run many dialogues in lockstep and answer the decision calls of one round in one batch. Returns the number
    of calls. Each dialogue still sees its own sessions strictly in order."""
    live = []
    for m, h in zip(methods, histories):
        g = m.steps(h)
        try:
            live.append((g, next(g)))
        except StopIteration:
            pass
    n = r = 0
    while live:
        flat = [c for _, cs in live for c in cs]
        ans = decide.answer(flat)
        n, r, a, nxt = n + len(flat), r + 1, 0, []
        for g, cs in live:
            part = ans[a:a + len(cs)]
            a += len(cs)
            try:
                nxt.append((g, g.send(part)))
            except StopIteration:
                pass
        live = nxt
        if log:
            log(f"update round {r}: {len(flat)} decisions, {len(live)} dialogues still open")
    return n
