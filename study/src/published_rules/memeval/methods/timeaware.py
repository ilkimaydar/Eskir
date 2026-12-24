"""Methods that take a time range from the question, and forgetting by age."""
from __future__ import annotations

import datetime as dt
import hashlib

import numpy as np

from ..index import top
from .base import Method, register


@register("window_rules")
class WindowRules(Method):
    rule = "date rules turn a time expression of the question into a range; only memories dated inside it are " \
           "ranked (similarity and BM25 fused); a range that selects nothing, or no expression, means no filter"
    source = "rule grounding of our earlier manuscript (code_v3/grounding/normalize.py); hard date filter as in " \
             "LongMemEval section 5.4, with rules in place of the model"
    needs = ("window",)

    def retrieve(self, question, asked_at, k):
        ix, allow = self.ix, self.allowed(asked_at)
        w = self.sh.window_of(question, asked_at)
        if w is not None:
            slack = float(self.p.get("slack_days", 2)) * 86400
            a, b = w[0].timestamp() - slack, w[1].timestamp() + slack
            t = ix.said
            if self.unit == "fact":                       # facts carry the date of the event
                t = np.array([(m.valid_from or m.said_at).timestamp() for m in ix.items])
            m = (t >= a) & (t < b)
            if allow is not None:
                m &= allow
            if m.any():
                allow = m
        return self.out(self.hybrid(question, allow), k)


@register("window_model")
class WindowModel(Method):
    rule = "re-implementation of the rule published in LongMemEval (time-aware query expansion): a language model " \
           "infers a date range from the question and its date or answers N/A; the range is widened by 2 days; " \
           "memories outside it are moved behind all others, none is removed"
    source = "LongMemEval src/index_expansion/temp_query_search_pruning.py (MIT); the original compares dates of " \
             "events extracted by a model, here the dates of the units (sessions for turns, events for facts)"
    needs = ("llm_range",)

    def retrieve(self, question, asked_at, k):
        r = self.hybrid(question, self.allowed(asked_at))
        w = self.sh.llm_range_of(question, asked_at)
        if w is not None:
            a = (w[0] - dt.timedelta(days=2)).date()
            b = (w[1] + dt.timedelta(days=2)).date()

            def inside(i: int) -> bool:
                m = self.ix.items[i]
                d = ((m.valid_from or m.said_at) if self.unit == "fact" else m.said_at).date()
                return a <= d <= b
            r = [x for x in r if inside(x[0])] + [x for x in r if not inside(x[0])]
        return self.out(r, k)


@register("newest_first")
class NewestFirst(Method):
    rule = "the candidates of the fused ranking are re-ordered by time, newest first, inside the best `head` of them"
    source = "a simple control: 'prefer the most recent memory', the instruction in Mem0's answer prompt, as a rule"

    def retrieve(self, question, asked_at, k):
        r = self.hybrid(question, self.allowed(asked_at))
        h = int(self.p.get("head", 20))
        head = sorted(r[:h], key=lambda t: (-self.ix.said[t[0]], -t[1]))
        return self.out(head + r[h:], k)


@register("forget_memorybank")
class MemoryBank(Method):
    rule = "re-implementation of the rule published in MemoryBank (arXiv 2305.10250): a memory survives with " \
           "probability exp(-t / S), t in days, strength S = 1 plus the number of recalls (none here); search is " \
           "top k by similarity over the survivors"
    source = "arXiv 2305.10250; code memory_retrieval/forget_memory.py (MIT) computes exp(-t / 5 * S)"

    def retrieve(self, question, asked_at, k):
        ix, allow = self.ix, self.allowed(asked_at)
        days = np.floor(np.maximum(0.0, asked_at.timestamp() - ix.said) / 86400.0)
        keep = np.exp(-days / float(self.p.get("strength", 1.0)))
        u = np.array([int.from_bytes(hashlib.blake2b(m.mid.encode(), digest_size=8).digest(), "little") / 2 ** 64
                      for m in ix.items])                 # one fixed draw per memory
        ok = u < keep
        if allow is not None:
            ok &= allow
        s = self.sim(question)
        return self.out([(i, s[i]) for i in top(s, min(k, self.sh.n_cand), ok)], k)
