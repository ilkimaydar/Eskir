"""The one interface of all memory methods and the resources they share.

    m = build("dense", shared)
    m.ingest(sessions)                       # chronological; may be called again with later sessions
    m.retrieve(question, asked_at, k)        # ranked list of Memory, best first

Fairness rules, enforced here and by whoever starts the run: one embedding model, one set of memory units per unit type, at most
`n_cand` memories taken from any first-stage ranking, at most k returned, one token budget for the context.
A plug-in method (the design step's) subclasses Method, calls `@register("name")` and gets the same Shared object.

A method that asks a language model at question time (a filter over candidates) defines two functions instead of
`retrieve`:
    ask(question, asked_at)                      -> list of prompts (each a list of messages); may be empty
    retrieve_with(question, asked_at, k, outs)   -> ranked list of Memory, given the outputs in the same order
Whoever starts the run collects the prompts of many questions and sends them in one batch, so such a method costs no more model
starts than any other; the number of prompts and their tokens are logged as the price of the method.
"""
from __future__ import annotations

import copy
import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..answer import Ranking
from ..embed import Cached
from ..index import Index, rrf, top
from ..schema import Memory, Question, Session
from ..units import fact_units, turn_units

REGISTRY: dict[str, type["Method"]] = {}


def register(name: str) -> Callable[[type["Method"]], type["Method"]]:
    def deco(cls: type["Method"]) -> type["Method"]:
        if name in REGISTRY:
            raise ValueError(f"method {name} is registered twice")
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


@dataclass
class Shared:
    embed: Cached
    n_cand: int = 100                                   # candidate budget of every first-stage ranking
    unit_tokens: int = 200                              # longest turn segment
    speakers: tuple[str, ...] | None = None             # keep only turns of these speakers, e.g. ("user",)
    facts_of: Callable[[Session], list[dict[str, Any]]] | None = None      # cached extraction, same for all
    conflicts: Any = None                               # conflict decisions, same for all (updates.py)
    window_of: Callable[[str, dt.datetime], tuple[dt.datetime, dt.datetime] | None] | None = None   # rules
    llm_range_of: Callable[[str, dt.datetime], tuple[dt.datetime, dt.datetime] | None] | None = None  # by a model
    pair_scorer: Callable[[list[dict[str, Any]]], list[float]] | None = None    # a published cross-encoder (asktime.py)
    prompts: dict[str, str] = field(default_factory=dict)      # published prompts for methods that ask at question time
    question: Question | None = None                    # set by whoever starts the run; read by the bounds and by filters by date
    _index: dict[Any, Index] = field(default_factory=dict)

    def units(self, sessions: Sequence[Session], unit: str) -> list[Memory]:
        if unit == "turn":
            return turn_units(sessions, self.unit_tokens, self.speakers)
        if self.facts_of is None:
            raise RuntimeError("fact units need Shared.facts_of (run the extraction step first)")
        if unit == "fact":
            return fact_units(sessions, self.facts_of)
        raise KeyError(unit)

    def keys(self, sessions: Sequence[Session]) -> list[str]:
        """Search keys of the turn units: the facts of the turn, a blank, the text (LongMemEval, join mode merge)."""
        by: dict[str, list[str]] = {}
        for f in self.units(sessions, "fact"):
            for t in f.tids:
                by.setdefault(t, []).append(f.text)
        return [" ".join(by.get(m.tids[0], [])) + " " + m.text for m in self.units(sessions, "turn")]

    def index(self, sessions: Sequence[Session], unit: str) -> Index:
        """Append-only index over the sessions, built once and shared by all methods that never change a memory. The key holds
        the sessions themselves: ids and times alone may be the same in two dialogues of a made-up set."""
        key = (unit, tuple(sessions))
        if key not in self._index:
            if len(self._index) > 3:
                self._index.pop(next(iter(self._index)))
            if unit == "turn_facts":                        # shown: the turn; searched: its facts and the turn
                self._index[key] = Index(self.units(sessions, "turn"), self.embed, self.keys(sessions))
            else:
                self._index[key] = Index(self.units(sessions, unit), self.embed)
        return self._index[key]


class Method:
    name = "?"
    rule = "?"                      # one sentence: which published rule this is
    source = ""                     # where the rule is published
    needs = ()                      # of: facts, conflicts, window, llm_range, pair_scorer, question
    default_unit = "turn"

    def __init__(self, shared: Shared, unit: str | None = None, known_filter: bool = False, **params: Any) -> None:
        self.sh = shared
        self.unit = unit or self.default_unit
        self.known_filter = known_filter            # True: drop memories stated after asked_at (not in the originals)
        self.render = params.pop("render", None)    # "said", "interval" or "undated": how dates are printed, whatever the store
        self.order = params.pop("order", None)      # "newest first": printed in this order (the choice of memories stays)
        self.say = params.pop("say", "")            # name of a prompt file whose text is added to the reader's instruction
        self.p = params
        self.sessions: list[Session] = []
        self.ix: Index | None = None

    # ---- write path -------------------------------------------------------------------------------------
    def ingest(self, sessions: Sequence[Session]) -> None:
        last = self.sessions[-1].when if self.sessions else None
        for s in sessions:
            if last is not None and s.when < last:
                raise ValueError("sessions must arrive in time order")
            last = s.when
        self.sessions += list(sessions)
        self.ix = self.sh.index(self.sessions, self.unit)

    # ---- read path --------------------------------------------------------------------------------------
    asks = False                    # True for methods with ask / retrieve_with
    ask_new: int | None = None      # longest answer to these prompts in tokens; None: whoever starts the run's default

    def retrieve(self, question: str, asked_at: dt.datetime, k: int) -> list[Memory]:
        raise NotImplementedError

    def ask(self, question: str, asked_at: dt.datetime) -> list[list[dict[str, str]]]:
        raise NotImplementedError

    def retrieve_with(self, question: str, asked_at: dt.datetime, k: int, outs: list[str]) -> list[Memory]:
        raise NotImplementedError

    # ---- helpers ----------------------------------------------------------------------------------------
    def styled(self, ranked: list[Memory]) -> list[Memory]:
        """The same memories in the print format of `render`: separates what a store does from how it prints."""
        if self.render:
            for m in ranked:
                m.show = self.render
        return Ranking(ranked, getattr(ranked, "hidden", ()), self.order == "newest first", self.say) if self.order or self.say else ranked

    def at(self, asked_at: dt.datetime) -> dt.datetime:
        """The time asked about, for filters by date only (they are given it; a question that looks back names it). Everything
        else, ages and the date shown to a model, uses the moment of asking."""
        q = self.sh.question
        return q.about if q is not None and q.about is not None and q.asked_at == asked_at else asked_at

    def allowed(self, asked_at: dt.datetime) -> np.ndarray | None:
        assert self.ix is not None
        return self.ix.said <= self.at(asked_at).timestamp() if self.known_filter else None

    def sim(self, question: str) -> np.ndarray:
        assert self.ix is not None
        return self.ix.X @ self.sh.embed([question], "query")[0]

    def hybrid(self, question: str, allow: np.ndarray | None, const: float = 60.0) -> list[tuple[int, float]]:
        assert self.ix is not None
        n = self.sh.n_cand
        return rrf([top(self.sim(question), n, allow), top(self.ix.bm.scores(question), n, allow, positive=True)], const)

    def out(self, ranked: Sequence[tuple[int, float]], k: int) -> list[Memory]:
        assert self.ix is not None
        res = []
        for i, s in list(ranked)[:k]:
            m = copy.copy(self.ix.items[int(i)])
            m.score = float(s)
            res.append(m)
        return res


def minmax_safe(v: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; a constant vector becomes ones (HippoRAG's convention)."""
    if len(v) == 0:
        return v
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo) if hi > lo else np.ones_like(v)


def build(spec: str | dict[str, Any], shared: Shared) -> Method:
    """`"dense"`, `"dense@fact"`, `"dense+known"` or a dict with name and parameters."""
    if isinstance(spec, dict):
        d = dict(spec)
        return REGISTRY[d.pop("name")](shared, **d)
    name, kw = spec, {}
    if name.endswith("+known"):
        name, kw["known_filter"] = name[:-6], True
    if "@" in name:
        name, kw["unit"] = name.split("@")
    return REGISTRY[name](shared, **kw)
