"""Rules that decide at question time which of the retrieved memories is outdated: a model lists the matching statements
and the newest one wins (published); a trained cross-encoder that reads the question, a source and a target memory
(published); pair tests that see the question (published); one call in which a model names the outdated ones among all
retrieved memories (control, ours)."""
from __future__ import annotations

import copy
import datetime as dt
import re
from typing import Any, Sequence

from ..answer import Ranking, day
from ..conflicts import all_objects, first_json
from ..text import words
from .base import Method, register


@register("newest_extracted")
class NewestExtracted(Method):
    """Parameters: first (10) memories shown to the model; ranking "bm25" (as published) or "hybrid"."""

    rule = "re-implementation of the rule published in 'Reliable Post-Retrieval Assembly for Agent Memory' (arXiv " \
           "2606.01435): a model lists every retrieved message that answers the question, code keeps the one with the " \
           "largest time stamp; the reading model sees only that statement"
    source = "scripts/15_longmemeval_cross_benchmark.py at commit 7d319f460b (MIT)"
    asks = True
    ask_new = 700

    def _best(self, question, asked_at):
        n, ok = int(self.p.get("first", 10)), self.allowed(asked_at)
        if self.p.get("ranking", "bm25") == "bm25":
            from ..index import top
            s = self.ix.bm.scores(question)
            return [int(i) for i in top(s, n, ok, positive=True)]
        return [i for i, _ in self.hybrid(question, ok)[:n]]

    def ask(self, question, asked_at):
        pool = "\n".join(f"{int(self.ix.said[i])}. {self.ix.items[i].text}" for i in self._best(question, asked_at))
        u = self.sh.prompts["newest_candidates"].replace("<<QUESTION>>", question).replace("<<POOL>>", pool)
        return [[{"role": "user", "content": u}]]

    def retrieve_with(self, question, asked_at, k, outs):
        o = first_json(outs[0])
        rows = o.get("candidates") if isinstance(o, dict) else o if isinstance(o, list) else None
        rows = rows if isinstance(rows, list) else [r for r in all_objects(outs[0]) if "serial" in r]

        def serial(r: dict[str, Any]) -> int:
            try:
                return int(r.get("serial", 0))
            except (TypeError, ValueError):
                return 0
        rows = [r for r in rows if isinstance(r, dict) and str(r.get("fact_text") or r.get("answer_entity") or "").strip()]
        if not rows:
            return []
        best = max(rows, key=serial)                          # the first one among equal time stamps, as published
        txt = str(best.get("fact_text") or best.get("answer_entity")).strip()
        a = set(words(txt))
        pool = self._best(question, asked_at)                 # provenance: the shown message it was copied from
        src = max(pool, key=lambda i: (abs(self.ix.said[i] - serial(best)) < 1, len(a & set(words(self.ix.items[i].text)))))
        m = copy.copy(self.ix.items[src])
        m.text, m.score = txt, 1.0
        return [m]


@register("validity_convmemory")
class ConvMemoryValidity(Method):
    """The original checkpoint is used (Shared.pair_scorer). Parameters: first (30) candidates; later_only=True gives
    the scorer only later statements as sources (not in the original, which has no time)."""

    rule = "the validity layer published in ConvMemory v3 (arXiv 2606.26753), demote mode, with its released " \
           "cross-encoder: every candidate gets the highest score 'should be demoted for this user query' over all " \
           "other candidates as source; from the threshold on it is moved behind the candidates that are kept"
    source = "convmemory 0.6.0 validity.py (MIT), checkpoint Purdy0228/ConvMemory-v3-Validity-Context (MIT)"
    needs = ("pair_scorer",)

    def retrieve(self, question, asked_at, k):
        r = self.hybrid(question, self.allowed(asked_at))
        n = int(self.p.get("first", 30))
        head = [i for i, _ in r[:n]]
        it, said = self.ix.items, self.ix.said
        pairs = [(a, b) for a in head for b in head if a != b and (not self.p.get("later_only") or said[b] > said[a])]
        v = self.sh.pair_scorer([{"query": question, "target": {"text": it[a].text}, "source": {"text": it[b].text}}
                                 for a, b in pairs]) if pairs else []
        best = {a: 0.0 for a in head}
        for (a, _), x in zip(pairs, v):
            best[a] = max(best[a], float(x))
        t = float(self.p.get("threshold", getattr(self.sh.pair_scorer, "threshold", 0.35)))
        # score minus confidence, as in the package; the rank scores are far below 0.35, so demoted ones go behind
        s = {i: x - (best[i] if best.get(i, 0.0) >= t else 0.0) for i, x in r}
        return self.out(sorted(s.items(), key=lambda kv: -kv[1]), k)


@register("prune_pmem")
class PairPruning(Method):
    """Parameters: first (12) turns nearest to the question, near (0.55) the similarity from which a pair is tested. As in
    the manuscript the dates give the direction and the model never says which value is older."""

    rule = "re-implementation of the rule published in P-Mem (arXiv 2609.25054), pruning at reading time: of the 12 turns " \
           "nearest to the question every pair with a similarity of at least 0.55 and different dates is shown to a " \
           "model together with the question; if both state different values of the asked attribute, the earlier one is dropped"
    source = "paper, section 3.4 and appendix B.1; no code and no prompt are published, the wording is ours (pmem_pair.txt)"
    asks = True
    ask_new = 4

    def _pairs(self, question, asked_at):
        from ..index import top
        s = self.sim(question)
        r = [int(i) for i in top(s, self.sh.n_cand, self.allowed(asked_at))]
        head = sorted(r[:int(self.p.get("first", 12))], key=lambda i: (self.ix.said[i], i))
        C = self.ix.X[head] @ self.ix.X[head].T
        it = self.ix.items
        return s, r, [(a, b) for x, a in enumerate(head) for y, b in enumerate(head) if y > x
                      and C[x, y] >= self.p.get("near", 0.55) and it[a].said_at.date() < it[b].said_at.date()]

    def ask(self, question, asked_at):
        it, out = self.ix.items, []
        for a, b in self._pairs(question, asked_at)[2]:
            u = self.sh.prompts["pmem_pair"]
            for k, v in (("<<DAY_A>>", day(it[a].said_at)), ("<<DAY_B>>", day(it[b].said_at)), ("<<QUESTION>>", question), ("<<A>>", it[a].text), ("<<B>>", it[b].text)):
                u = u.replace(k, " ".join(v.split()))
            out.append([{"role": "user", "content": u}])
        return out

    def retrieve_with(self, question, asked_at, k, outs):
        s, r, pairs = self._pairs(question, asked_at)
        drop = {a for (a, _), x in zip(pairs, outs) if re.match(r"\W*yes\b", x.lower())}
        return Ranking(self.out([(i, float(s[i])) for i in r], k), [p for p, i in enumerate(r[:k]) if i in drop])


@register("list_filter")
class ListFilter(Method):
    """Parameter first (20): so many candidates of the fused ranking are shown, oldest first, with their dates."""

    rule = "control, ours: a model reads the question and the retrieved memories once, as one dated list, and names the " \
           "outdated ones; these are hidden. The cheap rival of tests pair by pair: one call for a question"
    source = "prompt prompts/list_outdated.txt, wording of the pair test of the paper; the idea of forgetting for one " \
             "question without deleting is published in arXiv 2609.10263 and 2611.15729 (no code, no prompts)"
    asks = True
    ask_new = 60

    def _shown(self, question, asked_at):
        r = [i for i, _ in self.hybrid(question, self.allowed(asked_at))]
        return r, sorted(r[:int(self.p.get("first", 20))], key=lambda i: (self.ix.said[i], i))

    def ask(self, question, asked_at):
        _, shown = self._shown(question, asked_at)
        it = self.ix.items
        notes = "\n".join(f"{n}. [{day(it[i].said_at)}] " + (f"{it[i].speaker}: " if it[i].speaker.lower() in ("user", "assistant") else "") + " ".join(it[i].text.split())
                          for n, i in enumerate(shown, 1))
        u = self.sh.prompts["list_outdated"].replace("<<ASKED>>", day(asked_at)).replace("<<QUESTION>>", " ".join(question.split())).replace("<<NOTES>>", notes)
        return [[{"role": "user", "content": u}]]

    def retrieve_with(self, question, asked_at, k, outs):
        r, shown = self._shown(question, asked_at)
        a = outs[0].rsplit("</think>", 1)[-1].lower()
        named = set() if re.match(r"\W*(none|no)\b", a) else {int(x) for x in re.findall(r"\d+", a)}
        out = {shown[n - 1] for n in named if 1 <= n <= len(shown)}
        return Ranking(self.out([(i, 1.0 / (p + 1)) for p, i in enumerate(r)], k), [p for p, i in enumerate(r[:k]) if i in out])


class ConvMemoryScorer:
    """Loads the released checkpoint with the released package (pip install convmemory==0.6.0), pinned revision."""

    REPO, REV = "Purdy0228/ConvMemory-v3-Validity-Context", "fe0cb8dbb4b467d7c087efc998a9f6bd55ab5f6e"

    def __init__(self, device: str | None = None, batch: int = 256) -> None:
        from convmemory.validity import ValidityEvidenceModule
        from huggingface_hub import snapshot_download
        self.m = ValidityEvidenceModule.from_pretrained(snapshot_download(self.REPO, revision=self.REV), device=device)
        self.m.config.cross_encoder_batch_size = batch
        self.threshold = float(self.m.config.demote_threshold)
        self.name = f"{self.REPO}@{self.REV[:10]}, demote threshold {self.threshold}"
        self.pairs = 0                                        # pairs that the model has read (repeated ones are kept)
        self.mem: dict[tuple[str, str, str], float] = {}

    def __call__(self, pairs: Sequence[dict[str, Any]]) -> list[float]:
        keys = [(p["query"], p["target"]["text"], p["source"]["text"]) for p in pairs]
        new = {k: p for k, p in zip(keys, pairs) if k not in self.mem}
        order = sorted(new, key=lambda k: (len(k[1]) + len(k[2]), k))
        self.pairs += len(order)
        self.mem.update(zip(order, map(float, self.m.score_evidence_pairs([new[k] for k in order])))) if order else None
        return [self.mem[k] for k in keys]
