"""Entity links: the boost of Mem0 2.x and a compact form of the graph search of HippoRAG 2 (no time in either)."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from ..conflicts import norm
from ..index import Index, top
from .base import Method, minmax_safe, register

_CAP = re.compile(r"\b[A-Z][a-zA-Z0-9&'-]+(?:\s+(?:of|the|de|van|von)?\s*[A-Z][a-zA-Z0-9&'-]+)*")
_QUO = re.compile(r"[\"“']([^\"”']{3,60})[\"”']")
_NOT = frozenset("what when where who which whom whose why how did does do is are was were have has had can could would "
                 "should will i the a an my in on at for from if and or but so by we you he she they it this that "
                 "monday tuesday wednesday thursday friday saturday sunday january february march april may june july "
                 "august september october november december yes no thanks hey hi wow".split())


def entities(text: str) -> list[str]:
    """Names and quoted titles by surface form (the original uses a spaCy pipeline)."""
    out = []
    for m in list(_CAP.finditer(text)) + list(_QUO.finditer(text)):
        w = m.group(1) if m.re is _QUO else m.group(0)
        t = [x for x in w.split()]
        while t and t[0].lower() in _NOT:
            t = t[1:]
        if t:
            out.append(" ".join(t))
    return list(dict.fromkeys(e for e in out if e.lower() not in _NOT))


def entity_boost(question: str, ix: Index) -> dict[int, float]:
    """0.5 * similarity / (1 + 0.001 (n - 1)^2) for every memory linked to an entity of the question; exact
    normalised names stand for the original's similarity >= 0.5 between entity embeddings."""
    if not hasattr(ix, "_ents"):
        d: dict[str, list[int]] = {}
        for i, m in enumerate(ix.items):
            for e in entities(m.text):
                d.setdefault(norm(e), []).append(i)
        ix._ents = d                                       # type: ignore[attr-defined]
    b: dict[int, float] = {}
    for e in entities(question)[:8]:
        rows = ix._ents.get(norm(e), [])                   # type: ignore[attr-defined]
        w = 0.5 / (1.0 + 0.001 * (max(len(rows), 1) - 1) ** 2)
        for i in rows:
            b[i] = max(b.get(i, 0.0), w)
    return b


@register("graph_hipporag2")
class HippoRAG2(Method):
    rule = "re-implementation of the rule published in HippoRAG 2 (arXiv 2502.14802): the 5 facts most similar to " \
           "the question seed their subject and object nodes, all passages are seeds with weight 0.05, personalised " \
           "PageRank (damping 0.5) ranks the passages; time is not used; the model filter of facts is left out"
    source = "src/hipporag/HippoRAG.py (MIT)"
    needs = ("facts",)
    default_unit = "turn"

    def ingest(self, sessions) -> None:
        super().ingest(sessions)
        self.fx = self.sh.index(self.sessions, "fact")
        self.G: Any = None

    def _graph(self) -> None:
        from scipy.sparse import coo_matrix
        node: dict[str, int] = {}
        P = len(self.ix)
        by_tid: dict[str, list[int]] = {}
        for i, m in enumerate(self.ix.items):
            for t in m.tids:
                by_tid.setdefault(t, []).append(i)
        r, c, v = [], [], []
        self.ends: list[tuple[int, int]] = []
        occ: dict[int, set[int]] = {}
        for m in self.fx.items:
            a, b = norm(m.fact.get("subject", "")) or "?", norm(m.fact.get("value", "")) or norm(m.text)
            x, y = (P + node.setdefault(e, len(node)) for e in (a, b))
            self.ends.append((x, y))
            r.append(x), c.append(y), v.append(1.0)
            for t in m.tids:
                for p in by_tid.get(t, []):
                    for e in (x, y):
                        r.append(p), c.append(e), v.append(1.0)
                        occ.setdefault(e, set()).add(p)
        n = P + len(node)
        A = coo_matrix((v + v, (r + c, c + r)), shape=(n, n)).tocsr()
        names = sorted(node, key=node.get)
        if names:                                          # synonym edges: similarity >= 0.8
            E = self.sh.embed(names)
            S = E @ E.T
            i, j = np.where(np.triu(S, 1) >= 0.8)
            A = A + coo_matrix((np.r_[S[i, j], S[i, j]], (np.r_[i, j] + P, np.r_[j, i] + P)), shape=(n, n)).tocsr()
        d = np.asarray(A.sum(axis=1)).ravel()
        from scipy.sparse import diags
        self.G = (A.T @ diags(np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0))).tocsr()
        self.occ, self.n_nodes, self.P = occ, n, P

    def retrieve(self, question, asked_at, k):
        if len(self.ix) == 0:
            return []
        if self.G is None:
            self._graph()
        seed = np.zeros(self.n_nodes)
        cnt = np.zeros(self.n_nodes)
        q = self.sh.embed([question], "query")[0]
        if len(self.fx):
            fs = minmax_safe(self.fx.X @ q)
            for i in top(fs, 5):
                for e in self.ends[int(i)]:
                    seed[e] += fs[i] / max(1, len(self.occ.get(e, ())))
                    cnt[e] += 1
        seed = np.where(cnt > 0, seed / np.maximum(cnt, 1), 0.0)
        seed[:self.P] += 0.05 * minmax_safe(self.ix.X @ q)
        if seed.sum() <= 0:
            seed[:self.P] = 1.0
        seed /= seed.sum()
        x = seed.copy()
        for _ in range(60):
            y = 0.5 * (self.G @ x)
            y += (1.0 - y.sum()) * seed
            if np.abs(y - x).sum() < 1e-10:
                x = y
                break
            x = y
        s = x[:self.P]
        return self.out([(i, s[i]) for i in top(s, min(k, self.sh.n_cand), self.allowed(asked_at))], k)
