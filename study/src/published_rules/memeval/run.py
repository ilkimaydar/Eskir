"""The experiment driver: data -> memories -> contexts -> answers -> scores, for a grid of methods and models.

protocol "live"    each question sees a store that was filled only up to the asked time (the usual evaluation)
protocol "replay"  the store has seen the whole history, the question is asked about a past moment ("As of ...")
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from collections import defaultdict
from typing import Any, Callable, Sequence

from .answer import Context, Ranking, build_context, messages, range_messages, read_range
from .conflicts import KeyedDecider
from .embed import Cached
from .extract import FactStore
from .methods import REGISTRY, Shared, build
from .methods.updates import Updating, ingest_many
from .schema import Dialogue, Question, Session
from .scoring import CLASSES, classify, context_flags, evidence_values, exact, judge_messages, match, read_verdict, \
    token_f1
from .window import rule_window


READ_ONLY = ("name", "asof", "known_filter", "render", "order", "say", "router")      # parameters that do not change what a store writes


def spec_name(spec: str | dict[str, Any]) -> str:
    if isinstance(spec, str):
        return spec
    d = dict(spec)
    n = d.pop("label", None)
    return n or d.pop("name") + "".join(f",{k}={v}" for k, v in sorted(d.items()))


def _clean(spec: str | dict[str, Any]) -> str | dict[str, Any]:
    return {k: v for k, v in spec.items() if k != "label"} if isinstance(spec, dict) else spec


def needs(specs: Sequence[str | dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for s in specs:
        name = (s["name"] if isinstance(s, dict) else s.replace("+known", "").split("@")[0])
        c = REGISTRY[name]
        unit = s.get("unit") if isinstance(s, dict) else (s.replace("+known", "").split("@") + [None])[1]
        out |= set(c.needs) | ({"facts"} if (unit or c.default_unit) in ("fact", "turn_facts") else set())
        out |= {"keys"} if (unit or c.default_unit) == "turn_facts" else set()
    return out


class Runner:
    """Holds what all methods share. `decider`, `engine_ranges` and `facts` are only needed by some methods."""

    def __init__(self, dialogues: dict[str, Dialogue], questions: Sequence[Question], embed: Cached,
                 prompts: dict[str, str], k: int = 20, budget: int = 1500, n_cand: int = 100, unit_tokens: int = 200, speakers: tuple[str, ...] | None = None,
                 facts: FactStore | None = None, decider: Any = None, range_engine: Any = None,
                 filter_engine: Any = None, filter_new: int = 80, pair_scorer: Any = None,
                 cuts: dict[str, tuple[int, int]] | None = None,
                 log: Callable[[str], None] = print) -> None:
        self.D, self.Q, self.embed, self.prompts = dialogues, list(questions), embed, prompts
        self.k, self.budget, self.n_cand, self.unit_tokens, self.speakers = k, budget, n_cand, unit_tokens, speakers
        self.facts, self.decider, self.range_engine, self.log = facts, decider or KeyedDecider(), range_engine, log
        self.filter_engine, self.filter_new, self.pair_scorer = filter_engine, filter_new, pair_scorer
        self.cuts = cuts                                   # several (items, tokens) limits read from one ranking
        self.ranges: dict[tuple[str, dt.datetime], Any] = {}
        self.ev = {}
        for q in self.Q:
            want = {e.tid for e in q.evidence}
            self.ev[q.qid] = evidence_values(q, {t.tid: t.text for s in dialogues[q.did].sessions for t in s.turns
                                                 if t.tid in want} if want else {})

    def shared(self) -> Shared:
        return Shared(self.embed, self.n_cand, self.unit_tokens, self.speakers, self.facts, self.decider, rule_window,
                      lambda q, t: self.ranges[(q, t)], self.pair_scorer, self.prompts)

    def history(self, q: Question, protocol: str) -> tuple[Session, ...]:
        return self.D[q.did].upto(q.asked_at if protocol == "live" else None)

    # ---------------------------------------------------------------------------------------------- retrieval
    def retrieve(self, specs: Sequence[str | dict[str, Any]], protocol: str = "live",
                 keep: Callable[[str, Question, Context], Context | None] | None = None,
                 ranked_to: Callable[[str, Question, list[Any]], None] | None = None) -> dict[str, dict[str, Context]]:
        """Contexts by method and question. Texts are embedded at once; updating stores of many dialogues run in
        lockstep, so that a model that decides about conflicts sees large batches. `keep` sees every context,
        `ranked_to` every ranking before it is cut."""
        want = needs(specs)
        if "facts" in want and self.facts is None:
            raise RuntimeError("these methods need facts: run FactStore.fill first")
        if "llm_range" in want:
            todo = [q for q in self.Q if (q.text, q.asked_at) not in self.ranges]
            outs = self.range_engine.chat([range_messages(q.text, q.asked_at, self.prompts) for q in todo], max_new=60)
            self.ranges.update({(q.text, q.asked_at): read_range(o, q.asked_at) for q, o in zip(todo, outs)})
            self.log(f"date ranges by the model: {sum(v is not None for v in self.ranges.values())} of {len(self.ranges)}")
        groups: dict[tuple[str, int], list[Question]] = defaultdict(list)     # one store per dialogue and prefix
        for q in self.Q:
            groups[(q.did, len(self.history(q, protocol)))].append(q)
        t = time.time()
        sh0 = self.shared()
        seen, texts = set(), []
        for did, n in groups:
            for s in self.D[did].sessions[:n]:
                if (did, s.sid) not in seen:
                    seen.add((did, s.sid))
                    texts += [m.text for m in sh0.units([s], "turn")]
                    if "facts" in want:
                        texts += [m.text for m in sh0.units([s], "fact")]
                    if "keys" in want:
                        texts += sh0.keys([s])
        n_new = self.embed.warm(texts, log=self.log if len(texts) > 20000 else None)
        self.embed.warm([q.text for q in self.Q], "query")
        self.log(f"{len(groups)} stores, {len(texts)} memories, {n_new} new texts embedded in {time.time() - t:.1f} s")
        cuts = {"": (self.k, self.budget)} if not self.cuts else {" | " + c: v for c, v in self.cuts.items()}
        out: dict[str, dict[str, Context]] = {spec_name(s) + c: {} for s in specs for c in cuts}
        up = [s for s in specs if issubclass(REGISTRY[(s["name"] if isinstance(s, dict) else
                                                       s.replace("+known", "").split("@")[0])], Updating)]
        ready: dict[tuple[str, tuple[str, int]], Any] = {}
        self.updates: dict[str, dict[str, int]] = {}
        done: dict[Any, dict[Any, Any]] = {}
        cost: dict[Any, dict[str, int]] = {}                    # decisions asked for while the stores were written
        for s in up:                                       # variants that differ only in reading share one store
            c = _clean(s)
            c = {"name": c.replace("+known", "").split("@")[0], **({"known_filter": True} if "+known" in c else {})} \
                if isinstance(c, str) else dict(c)
            write = (c["name"], json.dumps({k: v for k, v in c.items() if k not in READ_ONLY},
                                           sort_keys=True))
            if write not in done:
                ms = {g: build({k: v for k, v in c.items() if k == "name" or k not in READ_ONLY}, self.shared())
                      for g in groups}
                said = lambda: sum(getattr(self.decider, "words", {}).values())                     # noqa: E731
                w0 = said()
                calls = ingest_many(list(ms.values()), [self.D[g[0]].sessions[:g[1]] for g in ms], self.decider)
                done[write] = ms
                cost[write] = {"calls": calls, "words": said() - w0, "stores": len(ms)}
                self.log(f"{c['name']}: {calls} conflict decisions over {len(ms)} stores")
            tot: dict[str, int] = defaultdict(int)
            for g, m in done[write].items():
                v = build(c, m.sh)                         # same store, own reading parameters
                v.items, v.V, v.alive, v._bm, v.version, v.sessions, v.log = (
                    m.items, m.V, m.alive, m._bm, m.version, m.sessions, m.log)
                ready[(spec_name(s), g)] = v
                for a, b in m.log.items():
                    tot[a] += b
            self.updates[spec_name(s)] = {**tot, **cost[write]}
        t = time.time()
        wait: list[tuple[str, Any, Question, list[Any]]] = []
        self.asked: dict[str, dict[str, int]] = {}

        def put(name: str, q: Question, ranked: list[Any]) -> None:
            lines: dict[int, tuple[str, int]] = {}
            if ranked_to:
                ranked_to(name, q, ranked.visible() if isinstance(ranked, Ranking) else ranked)
            for c, (k, budget) in cuts.items():
                ctx = build_context(ranked, budget, k, lines)
                if keep:
                    ctx = keep(name + c, q, ctx) or ctx
                out[name + c][q.qid] = ctx

        def flush() -> None:
            """Answer the question-time prompts of the waiting methods in one batch."""
            if not wait:
                return
            if any(w[3] for w in wait) and self.filter_engine is None:
                raise RuntimeError("a method asks a model at question time: give Runner(filter_engine=...)")
            ps = [(p, w[1].ask_new or self.filter_new) for w in wait for p in w[3]]
            outs = [""] * len(ps)
            for new in sorted({n for _, n in ps}):           # one batch for every output length
                ix = [i for i, (_, n) in enumerate(ps) if n == new]
                for i, o in zip(ix, self.filter_engine.chat([ps[i][0] for i in ix], max_new=new)):
                    outs[i] = o
            i = 0
            for name, m, q, ps in wait:
                m.sh.question = q
                put(name, q, m.styled(m.retrieve_with(q.text, q.asked_at, self.n_cand, outs[i:i + len(ps)])))
                i += len(ps)
                a = self.asked.setdefault(name, {"questions": 0, "prompts": 0, "words": 0})
                a["questions"] += 1
                a["prompts"] += len(ps)
                a["words"] += sum(len(x["content"].split()) for p in ps for x in p)
            wait.clear()

        for n, (g, qs) in enumerate(groups.items(), 1):
            sh = self.shared()
            for s in specs:
                name = spec_name(s)
                m = ready.get((name, g))
                if m is None:
                    m = build(_clean(s), sh)
                    m.ingest(self.D[g[0]].sessions[:g[1]])
                for q in qs:
                    m.sh.question = q
                    if m.asks:
                        wait.append((name, m, q, m.ask(q.text, q.asked_at)))
                    else:
                        put(name, q, m.styled(m.retrieve(q.text, q.asked_at, self.n_cand)))
            if n % 64 == 0:
                flush()
            if n % 100 == 0:
                self.log(f"retrieval: {n} of {len(groups)} stores in {time.time() - t:.0f} s")
        flush()
        self.log(f"retrieval for {len(specs)} methods and {len(self.Q)} questions: {time.time() - t:.1f} s")
        return out

    def retrieval_table(self, ctx: dict[str, dict[str, Context]]) -> list[dict[str, Any]]:
        """What the contexts hold, from labels alone: recall of the valid evidence, exposure to outdated and later
        facts. This part needs no language model."""
        rows = []
        for m, by in ctx.items():
            f = [(q, context_flags(q, by[q.qid], self.ev[q.qid])) for q in self.Q if q.qid in by]
            lab = [x for q, x in f if x["labelled"] and q.answerable]
            old = [x for _, x in f if x["labelled_old"]]
            fut = [x for q, x in f if q.ids("future")]
            tok = [by[q.qid].tokens for q, _ in f]
            r = {"method": m, "questions": len(f), "tokens": round(sum(tok) / max(1, len(tok)), 1),
                 "memories": round(sum(len(by[q.qid].used) for q, _ in f) / max(1, len(f)), 2)}
            for key, xs, k in (("evidence_any", lab, "has_current"), ("evidence_all", lab, "all_current"),
                               ("outdated_shown", old, "has_superseded"), ("outdated_only", old, "superseded_only"),
                               ("later_shown", fut, "has_future")):
                r[key] = round(sum(x[k] for x in xs) / len(xs), 4) if xs else None
                r["n_" + key] = len(xs)
            rows.append(r)
        return rows

    # ------------------------------------------------------------------------------------------------ answers
    def answer(self, ctx: dict[str, dict[str, Context]], engine: Any, style: str = "answer_short", max_new: int = 64,
               as_of: bool = False, judge: Any = None, judge_new: int = 10, path: str | None = None,
               order: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """Answers and scores. Methods are finished one after another and written at once, so that a stopped run
        keeps every finished method; answers themselves are cached by the engine.
        Scores of a row: match (strict value match), judge (verdict of the judge; without one, the match), and right, the main
        score: the match where the labels hold a value (gold_aliases), else the verdict. The error class follows `right`."""
        rows: list[dict[str, Any]] = []
        qs = {q.qid: q for q in self.Q}
        for m in order or list(ctx):
            by = ctx[m]
            ids = [q for q in qs if q in by]
            outs = engine.chat([messages(qs[i], by[i], self.prompts, style, as_of) for i in ids], max_new=max_new)
            outs = [o.rsplit("</think>", 1)[-1].strip() for o in outs]
            ver = [None] * len(ids)
            if judge is not None:
                ver = [read_verdict(v, judge.reasoning) for v in judge.chat([judge_messages(qs[i], o, self.prompts)
                                                                             for i, o in zip(ids, outs)], max_new=judge_new)]
            part = []
            for i, o, v in zip(ids, outs, ver):
                q = qs[i]
                mt = match(o, q) if q.answerable else None
                ok = v if v is not None else mt if mt is not None else classify(q, o, False, by[i], self.ev[i])[1]["abstained"]
                right = bool(mt if q.answerable and q.gold_aliases else ok)
                cl, fl = classify(q, o, right, by[i], self.ev[i])
                part.append({"qid": i, "cluster": q.cluster, "qtype": q.qtype, "method": m, "model": engine.name,
                             "question": q.text, "asked_at": q.asked_at.strftime("%Y-%m-%d %H:%M"), "gold": q.gold,
                             "response": o, "right": right, "judge": bool(ok), "judged_by": judge.name if judge is not None and v is not None else "match",
                             "match": bool(mt) if mt is not None else fl["abstained"], "exact": exact(o, q),
                             "f1": round(token_f1(o, q.gold), 4), "class": cl, "tokens": by[i].tokens,
                             "flags": [k for k, x in fl.items() if x], "qflags": list(q.flags)})
            rows += part
            if path:
                with open(path, "a", encoding="utf-8") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
            c = defaultdict(int)
            for r in part:
                c[r["class"]] += 1
            self.log(f"{engine.name.split('/')[-1]} | {m}: {c['correct']} of {len(part)} correct; " +
                     ", ".join(f"{c[x]} {x}" for x in CLASSES[1:] if c[x]))
        return rows


def context_dump(ctx: dict[str, dict[str, Context]]) -> dict[str, dict[str, Any]]:
    """Ids and hashes of every context, small enough to be stored with the results."""
    return {m: {q: [hashlib.sha256(c.text.encode()).hexdigest()[:12], [x.mid for x in c.used]] for q, c in by.items()}
            for m, by in ctx.items()}


def code_hash(folder: str | None = None) -> str:
    d = folder or os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for r, ds, fs in os.walk(d):
        ds.sort()
        for f in sorted(fs):
            if f.endswith((".py", ".txt", ".json")) and "__pycache__" not in r:
                h.update(f.encode() + b"\0" + open(os.path.join(r, f), "rb").read())
    return h.hexdigest()
