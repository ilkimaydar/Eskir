"""Rankings that ignore time, and the two published recency scores."""
from __future__ import annotations

import numpy as np

from ..index import top
from .base import Method, register


@register("dense")
class Dense(Method):
    rule = "top k by cosine similarity; time is ignored"
    source = "standard vector memory (for example Mem0 search before 2026, LangChain vector store)"

    def retrieve(self, question, asked_at, k):
        s = self.sim(question)
        return self.out([(i, s[i]) for i in top(s, min(k, self.sh.n_cand), self.allowed(asked_at))], k)


@register("bm25")
class Lexical(Method):
    rule = "top k by BM25; time is ignored"
    source = "Robertson and Zaragoza 2009; flat-bm25 of LongMemEval"

    def retrieve(self, question, asked_at, k):
        s = self.ix.bm.scores(question)
        return self.out([(i, s[i]) for i in top(s, min(k, self.sh.n_cand), self.allowed(asked_at), positive=True)], k)


@register("hybrid")
class Hybrid(Method):
    rule = "reciprocal rank fusion (constant 60) of the similarity and BM25 rankings; time is ignored"
    source = "Cormack et al. 2009"

    def retrieve(self, question, asked_at, k):
        return self.out(self.hybrid(question, self.allowed(asked_at)), k)


@register("keys_longmemeval")
class KeyExpansion(Hybrid):
    rule = "re-implementation of the rule published in LongMemEval (key = value + facts): a turn is searched by the " \
           "user facts found in it joined with its text, the turn itself is shown; fused ranking, time is ignored"
    source = "LongMemEval src/retrieval/index_expansion_utils.py, join mode merge (MIT)"
    needs = ("facts",)
    default_unit = "turn_facts"


@register("hybrid_sum")
class SumFusion(Method):
    """similarity + BM25 / (largest BM25 of the query), the two-signal form of the score of our earlier manuscript."""

    rule = "similarity plus BM25 divided by its largest value for the question; time is ignored"
    source = "earlier manuscript, section V-B with weight 1 on both signals"

    def score(self, question, asked_at) -> np.ndarray:
        b = self.ix.bm.scores(question)
        return self.sim(question) + (b / b.max() if len(b) and b.max() > 0 else 0.0)

    def retrieve(self, question, asked_at, k):
        s = self.score(question, asked_at)
        return self.out([(i, s[i]) for i in top(s, min(k, self.sh.n_cand), self.allowed(asked_at))], k)


@register("linear_unit")
class UnitScore(SumFusion):
    """The strongest untrained ranking of our earlier manuscript: weight 1 on similarity, BM25, the date window of the
    question and the speaker (the one person named in the question; user turns where the speakers are user and
    assistant). Recency has weight 0. It ranks; it knows nothing about replaced facts."""

    rule = "similarity + BM25 share + 1 if dated inside the range named in the question + 1 for the speaker asked about"
    source = "earlier manuscript, section V-B, unit weights"
    needs = ("window",)

    def score(self, question, asked_at):
        import re
        s = super().score(question, asked_at)
        w = self.sh.window_of(question, asked_at)
        if w is not None:
            slack = 2 * 86400.0
            s = s + ((self.ix.said >= w[0].timestamp() - slack) & (self.ix.said < w[1].timestamp() + slack))
        spk = [m.speaker for m in self.ix.items]
        names = sorted(set(spk) - {"user", "assistant", ""})
        if "user" in spk:
            s = s + np.array([x == "user" for x in spk], float)
        else:
            named = [x for x in names if re.search(rf"\b{re.escape(x)}\b", question)]
            if len(named) == 1:
                s = s + np.array([x == named[0] for x in spk], float)
        return s


def hours(asked_at, said: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, (asked_at.timestamp() - said) / 3600.0)


@register("recency_langchain")
class LangChainRecency(Method):
    rule = "re-implementation of the rule published in LangChain's TimeWeightedVectorStoreRetriever: the 100 most " \
           "similar memories plus the k newest, score = 0.99 ** hours since last access + similarity"
    source = "langchain_classic/retrievers/time_weighted_retriever.py (MIT)"

    def retrieve(self, question, asked_at, k):
        ix, allow = self.ix, self.allowed(asked_at)
        s = self.sim(question)
        pool = {int(i): float(s[i]) for i in top(s, self.sh.n_cand, allow)}
        rows = np.arange(len(ix)) if allow is None else np.flatnonzero(allow)
        for i in rows[-min(k, 4):]:                       # k = 4 newest documents in the original default
            pool.setdefault(int(i), 0.0)                  # default_salience None adds no relevance
        rec = (1.0 - self.p.get("decay_rate", 0.01)) ** hours(asked_at, ix.said)
        r = sorted(((i, v + rec[i]) for i, v in pool.items()), key=lambda t: (-t[1], -t[0]))
        return self.out(r, k)


def minmax(v: np.ndarray) -> np.ndarray:
    lo, hi = float(v.min()), float(v.max())
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)


@register("recency_genagents")
class GenerativeAgents(Method):
    rule = "re-implementation of the rule published in Generative Agents (Park et al. 2023): recency 0.995 ** hours " \
           "+ relevance (+ importance), each scaled to [0, 1] over all memories, weights 1"
    source = "arXiv 2304.03442, section 4.1; importance is used only if the memories carry a rating"

    def retrieve(self, question, asked_at, k):
        ix, allow = self.ix, self.allowed(asked_at)
        rows = np.arange(len(ix)) if allow is None else np.flatnonzero(allow)
        if len(rows) == 0:
            return []
        rec = 0.995 ** hours(asked_at, ix.said[rows])
        s = minmax(self.sim(question)[rows]) + minmax(rec)
        imp = self.p.get("importance_of")
        if imp is not None:
            s = s + minmax(np.array([imp(ix.items[i]) for i in rows], float))
        full = np.full(len(ix), -np.inf)
        full[rows] = s
        keep = np.zeros(len(ix), bool)
        keep[rows] = True
        return self.out([(i, full[i]) for i in top(full, min(k, self.sh.n_cand), keep)], k)


@register("mem0_2026")
class Mem0Additive(Method):
    rule = "re-implementation of the rule published in Mem0 2.x (April 2026): memories are only added, never changed; " \
           "score = (similarity + sigmoid(BM25) + entity boost) / number of active signals, similarity >= 0.1"
    source = "mem0/memory/main.py and mem0/utils/scoring.py, version 2.2.1 (Apache-2.0)"
    default_unit = "fact"

    @staticmethod
    def _sig(raw: np.ndarray, n_terms: int) -> np.ndarray:
        mid, steep = ((5.0, 0.7) if n_terms <= 3 else (7.0, 0.6) if n_terms <= 6 else (9.0, 0.5) if n_terms <= 9
                      else (10.0, 0.5) if n_terms <= 15 else (12.0, 0.5))
        return np.where(raw > 0, 1.0 / (1.0 + np.exp(-steep * (raw - mid))), 0.0)

    def retrieve(self, question, asked_at, k):
        from ..text import words
        from .graph import entity_boost
        ix, allow = self.ix, self.allowed(asked_at)
        s = self.sim(question)
        pool = top(s, min(max(4 * k, 60), self.sh.n_cand), allow)
        bm = ix.bm.scores(question)
        kw = set(int(i) for i in top(bm, min(max(4 * k, 60), self.sh.n_cand), allow, positive=True))
        b = self._sig(bm, len(words(question)))
        ent = entity_boost(question, ix)
        div = 1.0 + (1.0 if kw else 0.0) + (0.5 if ent else 0.0)
        r = [(int(i), (float(s[i]) + (float(b[i]) if int(i) in kw else 0.0) + ent.get(int(i), 0.0)) / div)
             for i in pool if s[i] >= 0.1]
        r.sort(key=lambda t: (-t[1], -t[0]))
        return self.out(r, k)
