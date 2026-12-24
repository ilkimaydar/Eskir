"""Controls: the evidence itself, with or without the outdated statement, no memory, the newest memories, and a
filter that knows the labels. They bound what a memory can do and measure how a reading model reacts to outdated
statements."""
from __future__ import annotations

import numpy as np

from ..scoring import contains
from .base import Method, register


@register("oracle")
class Oracle(Method):
    rule = "returns the labelled evidence that was true and known at the asked time, nothing else"
    source = "upper bound for the reading model"
    needs = ("question",)

    def retrieve(self, question, asked_at, k):
        q = self.sh.question
        if q is None or q.text != question:
            raise RuntimeError("the oracle needs Shared.question")
        ids = set(q.ids("current"))
        r = [i for i, m in enumerate(self.ix.items) if ids & set(m.tids)]
        if self.unit == "turn" and len(r) > k:            # long evidence turns: segments nearest to the question
            s = self.sim(question + " " + q.gold)
            r = sorted(sorted(r, key=lambda i: -s[i])[:k])
        return self.out([(i, 1.0) for i in r], k)


def holds(m, ids: set[str], vals: tuple[str, ...]) -> bool:
    return bool(ids & set(m.tids)) and (not vals or any(contains(m.text, v) for v in vals))


@register("controlled")
class Controlled(Method):
    """Parameter show: which labelled statements are given, a tuple of roles, e.g. ("current", "superseded").
    Parameter pad: number of other memories added from the fused ranking (never labelled ones), so that contexts with
    and without the outdated statement differ in nothing else."""

    rule = "gives chosen labelled statements and the same distractors to every variant"
    source = "control: accuracy with and without the outdated statement, with and without the needed one"
    needs = ("question",)

    def retrieve(self, question, asked_at, k):
        q = self.sh.question
        show = self.p.get("show", ("current",))
        ids = {t for r in show for t in q.ids(r)}
        lab = {e.tid for e in q.evidence}
        r = [(i, 1.0) for i, m in enumerate(self.ix.items) if ids & set(m.tids)][:max(4, len(ids) * 3)]
        allow = np.array([not lab & set(m.tids) and m.said_at <= asked_at for m in self.ix.items], bool)
        pad = int(self.p.get("pad", 0))
        return self.out(r + (self.hybrid(question, allow)[:pad] if pad and allow.any() else []), k)


@register("hybrid_label_filter")
class LabelFilter(Method):
    rule = "the fused ranking without the statements that the labels call outdated or later"
    source = "upper bound for every filter that works on the same ranking"
    needs = ("question",)

    def retrieve(self, question, asked_at, k):
        q = self.sh.question
        need = set(q.ids("current"))
        bad = [(set(q.ids("superseded")), q.outdated_values), (set(q.ids("future")), q.future_values)]
        ok = np.array([m.said_at <= asked_at and (bool(need & set(m.tids)) or not any(holds(m, i, ()) for i, _ in bad))
                       for m in self.ix.items], bool)
        return self.out(self.hybrid(question, ok), k)


@register("none")
class NoMemory(Method):
    rule = "returns nothing: what the reading model answers without a memory"
    source = "control"

    def retrieve(self, question, asked_at, k):
        return []


@register("last_k")
class LastK(Method):
    rule = "returns the k newest memories, whatever the question is"
    source = "control: a sliding window over the conversation"

    def retrieve(self, question, asked_at, k):
        ok = self.allowed(asked_at)
        rows = np.arange(len(self.ix)) if ok is None else np.flatnonzero(ok)
        return self.out([(int(i), 0.0) for i in rows[::-1][:k]], k)
