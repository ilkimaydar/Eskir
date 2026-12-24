"""The grid of the long runs: question sets x methods x reading models, with one model on the card at a time.

    b = Bench(embed, prompts, log=print)
    b.contexts(EvalSet(...), engine=..., facts=..., scorer=..., providers=[...])     # needs the extraction model at most
    b.read("qwen3-8b", engine); engine.close(); b.read("phi-4", engine2) ...           # answers, strict match at once
    b.judge(judge_engine)                                                              # verdicts for all distinct answers
    b.report(); b.pack()

Plug-in point for another method: a class with @register (see methods/base.py), named in the specs of a set, or a provider,
a function provider(eval_set, runner, engine, log) -> {name: {question id: ranked list of Memory}}. Its rankings are cut to the
same number of memories and tokens as all others, so a provider hides or re-orders and never builds its own context. A provider
that hides returns Ranking(all candidates, hidden places) from answer.py: what the unfiltered context shows and is not hidden
then stays in the context, and only the free room is filled."""
from __future__ import annotations

import base64
import gzip
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .answer import Context, Ranking, build_context, flipped, messages
from .run import Runner
from .schema import Dialogue, Question
from .scoring import CLASSES, context_flags, first_ranks, judge_messages, names_other
from .stats import bootstrap_mean, compare

FLAGS = ("has_current", "all_current", "has_superseded", "superseded_only", "has_future", "has_other", "one_holds_both", "any_later")


@dataclass
class EvalSet:
    name: str
    D: dict[str, Dialogue]
    Q: list[Question]
    parts: list[tuple[str, Any, list[Any]]]                   # (tag, who decides about conflicts, method specs)
    protocol: str = "live"
    cuts: dict[str, tuple[int, int]] = field(default_factory=lambda: {"10 memories": (10, 1500)})
    as_of: bool = False                                       # the old way of replay, see answer.messages; use datasets.look_back
    readers: tuple[str, ...] | None = None                    # None: all
    speakers: tuple[str, ...] | None = None                   # raw notes from these speakers only, e.g. ("user",); None: from all


def kind(q: Question) -> str:
    """changed: asks for a value that replaced another one (labelled, or marked by the loader with the flag "changed");
    between: asked before the replacement was known; earlier: asks now for a value that held before; deleted: the user asked to
    forget it, the right answer is that nothing is known; past: names an earlier time and is asked at the end of the history;
    none: the dialogue never says it; other: everything else."""
    if not q.answerable:
        return "deleted" if q.ids("superseded") or "deleted" in q.flags else "none"
    if q.about is not None:
        return "past"
    if q.ids("superseded") or "changed" in q.flags:
        return "changed"
    if q.ids("future"):
        return "between"
    return "earlier" if q.future_values else "other"


class Bench:
    def __init__(self, embed: Any, prompts: dict[str, str], log: Callable[[str], None] = print, minutes: float = 170.0,
                 t0: float | None = None, max_new: int = 64) -> None:
        self.embed, self.prompts, self.log, self.minutes, self.max_new = embed, prompts, log, minutes, max_new
        self.t0 = t0 or time.time()
        self.S: dict[str, EvalSet] = {}
        self.R: dict[str, Runner] = {}
        self.C: dict[str, dict[str, dict[str, Context]]] = {}
        self.E: dict[str, Any] = {}                           # reading models, also after they were closed (their cache is used)
        self.rows: list[dict[str, Any]] = []
        self.ranks: dict[str, dict[str, dict[str, list[int]]]] = {}
        self.cost: list[dict[str, Any]] = []
        self.skipped: list[str] = []
        self.newest_first: set[str] = set()                   # reading models that get every context from the newest memory to the oldest

    def left(self) -> float:
        return self.minutes - (time.time() - self.t0) / 60

    def _use(self, what: str, engine: Any, before: dict[str, float], t: float, **more: Any) -> None:
        d = {k: round(engine.stat[k] - before.get(k, 0), 1) for k in ("calls", "cached", "tok_in", "tok_out", "seconds", "cut") if k in engine.stat} if engine else {}
        self.cost.append({"what": what, **d, "wall_s": round(time.time() - t, 1), **more})

    # ---- contexts ---------------------------------------------------------------------------------------
    def contexts(self, s: EvalSet, engine: Any = None, facts: Any = None, scorer: Any = None, providers: Sequence[Callable[..., Any]] = ()) -> None:
        C: dict[str, dict[str, Context]] = {}
        ranks: dict[str, dict[str, list[int]]] = {}
        r = None
        for tag, decider, specs in s.parts:
            r = Runner(s.D, s.Q, self.embed, self.prompts, n_cand=100, unit_tokens=200, speakers=s.speakers, facts=facts, decider=decider, range_engine=engine,
                       filter_engine=engine, pair_scorer=scorer, cuts=s.cuts, log=self.log)
            mark = f" [{tag}]" if tag else ""

            def note(m: str, q: Question, ranked: list[Any], r_: Runner = r, mark_: str = mark) -> None:
                x = first_ranks(ranked, r_.ev[q.qid])
                ranks.setdefault(m + mark_, {})[q.qid] = [x["current"], x["superseded"], x["future"], x["other"]]
            t, a, k0 = time.time(), dict(engine.stat) if engine else {}, dict(getattr(decider, "by_kind", {}))
            c = r.retrieve(specs, s.protocol, ranked_to=note)
            made = {k: v - k0.get(k, 0) for k, v in getattr(decider, "by_kind", {}).items()}
            self._use(f"contexts {s.name}{mark}", engine, a, t, updates=r.updates, asked=r.asked, decisions=made, unreadable=getattr(decider, "bad", 0))
            for k, v in c.items():
                m, cut = k.rsplit(" | ", 1)
                C[f"{m}{mark} | {cut}"] = v
        assert r is not None
        for p in providers:
            t, a = time.time(), dict(engine.stat) if engine else {}
            for m, by in p(s, r, engine, self.log).items():
                miss = [q.qid for q in s.Q if q.qid not in by]
                if miss:
                    raise ValueError(f"provider method {m} gives no ranking for {len(miss)} questions of set {s.name}, e.g. {miss[0]}")
                for q in s.Q:
                    x = first_ranks(by[q.qid].visible() if isinstance(by[q.qid], Ranking) else by[q.qid], r.ev[q.qid])
                    ranks.setdefault(m, {})[q.qid] = [x["current"], x["superseded"], x["future"], x["other"]]
                    lines: dict[int, tuple[str, int]] = {}
                    for cut, (k, budget) in s.cuts.items():
                        C.setdefault(f"{m} | {cut}", {})[q.qid] = build_context(by[q.qid], budget, k, lines)
            self._use(f"provider {getattr(p, '__name__', p)} {s.name}", engine, a, t)
        self.S[s.name], self.R[s.name], self.C[s.name], self.ranks[s.name] = s, r, C, ranks

    # ---- answers ----------------------------------------------------------------------------------------
    def _for(self, key: str, n: str) -> dict[str, dict[str, Context]]:
        """The contexts of a set in the print order of a reading model."""
        return {m: {i: flipped(c) for i, c in by.items()} for m, by in self.C[n].items()} if key in self.newest_first else self.C[n]

    def read(self, key: str, engine: Any, only: Sequence[str] | None = None, reserve: float = 0.0, newest_first: bool = False) -> None:
        """Answers of one model for all sets it is meant for, in the order in which the sets were made. A set for which
        too little time is left is skipped and named in `skipped`. `newest_first`: the print order of all contexts for this
        model; a row that asks for the other order gets the other order."""
        self.E[key] = engine
        (self.newest_first.add if newest_first else self.newest_first.discard)(key)
        for n, s in self.S.items():
            if (only is not None and n not in only) or (s.readers is not None and key not in s.readers):
                continue
            by_id = {q.qid: q for q in s.Q}
            msgs = [messages(by_id[i], c, self.prompts, as_of=s.as_of) for by in self._for(key, n).values() for i, c in by.items()]
            size = sum(len(k) for k in {m[0]["content"] for m in msgs}) / 3.7           # tokens, estimated from distinct texts
            speed = engine.stat["tok_in"] / engine.stat["seconds"] if engine.stat["seconds"] > 5 else None
            if speed and size / speed / 60 > self.left() - reserve:
                self.skipped.append(f"{key} on {n}: needs about {size / speed / 60:.0f} minutes, {self.left() - reserve:.0f} left")
                self.log("SKIPPED " + self.skipped[-1])
                continue
            t, a = time.time(), dict(engine.stat)
            engine.chat(msgs, max_new=self.max_new)                                      # one large batch, then read from the cache
            self._use(f"answers {key} {n}", engine, a, t, prompts=len(msgs), distinct=len({m[0]["content"] for m in msgs}))
            self._collect(key, n, None, quiet=False)

    def _collect(self, key: str, n: str, judge: Any, judge_new: int = 300, quiet: bool = True) -> None:
        r, log = self.R[n], self.R[n].log
        if quiet:
            r.log = lambda s: None
        rows = r.answer(self._for(key, n), self.E[key], max_new=self.max_new, as_of=self.S[n].as_of, judge=judge, judge_new=judge_new)
        r.log = log
        ks = {q.qid: kind(q) for q in self.S[n].Q}
        self.rows = [x for x in self.rows if (x["set"], x["reader"]) != (n, key)]
        for x in rows:
            m, cut = x["method"].rsplit(" | ", 1)
            self.rows.append({**x, "set": n, "reader": key, "name": m, "cut": cut, "kind": ks[x["qid"]]})

    def judge(self, engine: Any, judge_new: int = 300) -> None:
        t, a, msgs = time.time(), dict(engine.stat), []
        for x in self.rows:
            msgs.append(judge_messages(self._q(x), x["response"], self.prompts))
        engine.chat(msgs, max_new=judge_new)
        self._use("judge", engine, a, t, verdicts=len(msgs))
        for n, key in sorted({(x["set"], x["reader"]) for x in self.rows}):
            self._collect(key, n, engine, judge_new)

    def _q(self, x: dict[str, Any]) -> Question:
        if not hasattr(self, "_by") or len(self._by) != sum(len(s.Q) for s in self.S.values()):
            self._by = {(n, q.qid): q for n, s in self.S.items() for q in s.Q}
        return self._by[(x["set"], x["qid"])]

    # ---- tables -----------------------------------------------------------------------------------------
    def report(self, references: Sequence[str] = ("hybrid", "hybrid@fact"), n_boot: int = 10000, field_: str = "right",
               n_flip: int = 20000) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """(table, comparisons). One line per set, cut, method and reader; every method against each reference on the same
        questions, over all questions and over those on changed values, Holm inside one family (set, reader, cut, kind, reference)."""
        table, comp = [], []
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for x in self.rows:
            groups[(x["set"], x["reader"], x["cut"])].append(x)
        for (n, reader, cut), xs in sorted(groups.items()):
            by: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for x in xs:
                by[x["name"]].append(x)
            for m, rs in by.items():
                b = bootstrap_mean([float(x[field_]) for x in rs], [x["cluster"] for x in rs], n_boot)
                k = {z: [sum(bool(x[field_]) for x in rs if x["kind"] == z), sum(x["kind"] == z for x in rs)] for z in sorted({x["kind"] for x in rs})}
                cl = {c: sum(x["class"] == c for x in rs) for c in CLASSES}
                f = {z: [sum(z in x["flags"] for x in rs if need in x["flags"]), sum(need in x["flags"] for x in rs)]
                     for z, need in (("all_current", "labelled"), ("has_superseded", "labelled_old"))}
                table.append({"set": n, "reader": reader, "cut": cut, "method": m, "n": b["n"], "accuracy": [round(b[z], 4) for z in ("mean", "lo", "hi")],
                              "match": round(float(np.mean([x["match"] for x in rs])), 4), "by_kind": k, "classes": cl, "shown": f,
                              "tokens": round(float(np.mean([x["tokens"] for x in rs])), 1)})
            for ref in references:
                if ref not in by:
                    continue
                for z in ("all", *sorted({x["kind"] for x in xs} & {"changed", "between", "past", "deleted", "other"})):
                    sub = [{**x, "method": x["name"]} for x in xs if z == "all" or x["kind"] == z]
                    for c in compare(sub, ref, field_, n_boot, n_flip):
                        comp.append({"set": n, "reader": reader, "cut": cut, "kind": z, "reference": ref, "method": c["method"], "n": c["boot"]["n"],
                                     "mean": round(c["mean"], 4), "mean_reference": round(c["mean_reference"], 4),
                                     **{w: round(c["boot"][w], 4) for w in ("diff", "lo", "hi", "p", "p_holm")},
                                     "mcnemar_p": round(c["mcnemar"]["p"], 5), "signflip_p": round(c["signflip"]["p"], 5)})
        return table, comp

    # ---- output -----------------------------------------------------------------------------------------
    def pack(self) -> dict[str, Any]:
        """Everything needed to recompute the tables, without the texts of the contexts."""
        res = sorted({x["response"] for x in self.rows})
        at = {x: i for i, x in enumerate(res)}
        ms, ss, rd = (sorted({x[k] for x in self.rows}) for k in ("method", "set", "reader"))
        im, is_, ir = ({x: i for i, x in enumerate(v)} for v in (ms, ss, rd))
        qs = {n: [q.qid for q in s.Q] for n, s in self.S.items()}
        iq = {n: {q: i for i, q in enumerate(v)} for n, v in qs.items()}
        both = lambda x: int(names_other(x["response"], self._q(x)))                         # noqa: E731
        ev = {n: {m: "".join("%02x" % sum(1 << i for i, f in enumerate(FLAGS) if g[f]) for q in self.S[n].Q for g in [context_flags(q, by[q.qid], self.R[n].ev[q.qid])])
                  for m, by in c.items()} for n, c in self.C.items()}
        return {"answers": res, "methods": ms, "sets": ss, "readers": rd, "questions": qs, "classes": list(CLASSES), "flag_bits": FLAGS,
                "kinds": {n: [kind(q) for q in s.Q] for n, s in self.S.items()}, "types": {n: [q.qtype for q in s.Q] for n, s in self.S.items()},
                "clusters": {n: [q.cluster for q in s.Q] for n, s in self.S.items()},
                "row_fields": ["set", "reader", "method", "question", "answer", "right", "judge", "match", "class", "judged_by_model", "names_other"],
                "rows": [[is_[x["set"]], ir[x["reader"]], im[x["method"]], iq[x["set"]][x["qid"]], at[x["response"]], int(x["right"]), int(x["judge"]), int(x["match"]),
                          CLASSES.index(x["class"]), int(x["judged_by"] != "match"), both(x)] for x in self.rows],
                "context_flags_hex": ev, "tokens": {n: {m: [c.tokens for c in by.values()] for m, by in c_.items()} for n, c_ in self.C.items()},
                "ranks_hex": {n: {m: "".join("%02x%02x%02x%02x" % tuple(by[q]) for q in qs[n]) for m, by in r.items()} for n, r in self.ranks.items()}}


def saved_pieces(notebook: str) -> dict[str, Any]:
    """Objects that an earlier run printed piece by piece ("===PIECE name i/n" ... "===END"), read from the executed notebook."""
    import re
    with open(notebook, encoding="utf-8") as f:
        nb = json.load(f)
    got: dict[str, dict[int, str]] = {}
    size: dict[str, int] = {}
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            t = "".join(o.get("text", []))
            for m in re.finditer(r"===PIECE (\S+) (\d+)/(\d+)\n(\S*)\n===END", t):
                got.setdefault(m[1], {})[int(m[2])] = m[4]
                size[m[1]] = int(m[3])
    return {k: unpieces([v[i] for i in range(1, size[k] + 1)]) for k, v in got.items() if len(v) == size[k]}


def pieces(obj: Any, limit: int = 850_000) -> list[str]:
    """One object as gzip + base64, cut into pieces that fit into the output of one notebook cell each."""
    z = base64.b64encode(gzip.compress(json.dumps(obj, ensure_ascii=False, default=str).encode(), 9)).decode()
    return [z[i:i + limit] for i in range(0, len(z), limit)] or [""]


def unpieces(ps: Sequence[str]) -> Any:
    return json.loads(gzip.decompress(base64.b64decode("".join(ps))))
