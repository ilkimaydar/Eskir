"""A store in which the category of a fact decides how it is replaced, how fast it fades and when it runs out: Fortunate Recall."""
from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

import numpy as np

from ..conflicts import Call, first_json
from ..index import top
from ..units import as_date
from .base import register
from .updates import Updating

# Category -> (decay per hour, weight of the decay in the score, floor of the score if the similarity is at least 0.85); values of the source
CATEGORY = {"IDENTITY_SELF_CONCEPT": (0.0015, 0.10, 0.95), "RELATIONAL_BONDS": (0.0015, 0.10, 0.95), "INTELLECTUAL_INTERESTS": (0.0020, 0.15, 0.90),
            "HEALTH_WELLBEING": (0.0025, 0.10, 0.95), "PROJECTS_ENDEAVORS": (0.0025, 0.30, 0.75), "HOBBIES_RECREATION": (0.0035, 0.20, 0.92),
            "PREFERENCES_HABITS": (0.0050, 0.20, 0.85), "FINANCIAL_MATERIAL": (0.0055, 0.05, 0.97), "OBLIGATIONS": (0.0060, 0.35, 0.70),
            "LOGISTICAL_CONTEXT": (0.0080, 0.40, 0.00), "OTHER": (0.0050, 0.20, 0.50)}
ADDS_UP = {"IDENTITY_SELF_CONCEPT", "RELATIONAL_BONDS", "HOBBIES_RECREATION", "INTELLECTUAL_INTERESTS", "HEALTH_WELLBEING"}        # replaced only from confidence 0.95 on, others from 0.80
_MONEY = re.compile(r"(?:[$\u20ac\u00a3\u00a5\u20ab]\s*[\d,]+(?:\.\d+)?|[\d,]+(?:\.\d+)?\s*(?:dong|pesos?|kroner?|kronor|dirhams?|euros?|dollars?|pounds?)|[\d,]+(?:\.\d+)?\s+(?:million|billion|thousand)\b|\d{1,3}(?:,\d{3}){2,})", re.I)
_BACK = ("before switching", "before he moved", "before she stopped", "before they changed", "before she moved", "before he stopped", "used to", "previously", "prior to",
         "back when", "old ", "former ", "original ")
_BACK_RE = [re.compile(p) for p in (r"\bhow (?:much|often|many) (?:was|were|did)\b", r"\bwhat (?:was|were|did)\b", r"\bbefore (?:he|she|they|it)\b", r"\bdid .+ before\b")]
_DROPPED_RE = [re.compile(p) for p in (r"\bis \w+ (?:still )?planning\b", r"\bis \w+ still (?:doing|going|working|looking|pursuing)\b", r"\bdoes \w+ still (?:plan|want|intend)\b",
                                       r"\bis \w+ still interested in\b", r"\bis \w+ (?:planning|going) to (?:buy|get|open|start|do)\b")]
OPENS = ("previous", "previously", "used to", "was", "before", "old", "earlier")        # its LongMemEval script shows replaced facts for update questions with one of these


def looks_back(q: str) -> bool:
    q = q.lower()
    return any(p in q for p in _BACK) or any(p.search(q) for p in _BACK_RE)


@register("typed_fortunate")
class Typed(Updating):
    """Parameter router: "none" = replaced facts are never shown (its search function by default); "words" = they are shown for
    questions with a word of OPENS (its LongMemEval script does this for questions of the benchmark's type knowledge-update; we
    do not read the type). dedup=False: the facts come without near copies (published stores)."""

    rule = "re-implementation of the rule published in Fortunate Recall (arXiv 2609.10413; code on Zenodo, record 20067778): a " \
           "model gives every fact a category, a slot (subject, attribute) and a confidence; a new fact switches off the active " \
           "facts of its slot, in categories that add up only from confidence 0.95 on; facts fade by category, dated ones run out " \
           "after 14 days; the category of the question adds candidates"
    source = "lifecycle_bank.py (ingest_turn, lifecycle_search) of the archive (CC BY 4.0)"
    asks, ask_new = True, 50

    def session(self, s, new):
        kinds = (yield [Call("type", new, [])])[0]
        for m, k in zip(new, kinds):
            cat = k.get("category") if k.get("category") in CATEGORY else "OTHER"
            slot = k.get("slot_key")
            slot = tuple(str(x) for x in slot) if isinstance(slot, (list, tuple)) and len(slot) == 2 else None
            sure = k.get("confidence") if isinstance(k.get("confidence"), (int, float)) else 0.9
            number = bool(k.get("has_numeric_value")) or bool(_MONEY.search(m.text))
            v = self.sh.embed([m.text])[0]
            open_ = np.array([x.known_to is None for x in self.items], bool)
            sim = self.V[:len(self.items)] @ v if self.items else np.zeros(0)
            if self.p.get("dedup", True) and not number and open_.any() and sim[open_].max() > 0.95:
                self.log["DUPLICATE"] += 1
                continue
            out = [i for i in np.flatnonzero(open_) if slot is not None and self.items[i].fact["_slot"] == slot] if sure >= (0.95 if cat in ADDS_UP else 0.80) else []
            if k.get("is_retracted") is True:
                out += [i for i in top(sim, 10, open_) if sim[i] > 0.85]
            for i in dict.fromkeys(int(i) for i in out):
                self.items[i].valid_to, self.items[i].known_to = m.valid_from or s.when, s.when
                self.log["CLOSE"] += 1
            m.fact = dict(m.fact, _category=cat, _slot=slot, _event=as_date(k.get("event_time"), None), _retracted=k.get("is_retracted") is True, _number=number)
            self.add(m)
            self.log["ADD"] += 1

    def ask(self, question, asked_at):
        return [[{"role": "system", "content": self.sh.prompts["fortunate_query"].strip()}, {"role": "user", "content": question}]]

    def retrieve(self, question, asked_at, k):
        return self.retrieve_with(question, asked_at, k, [""])

    def retrieve_with(self, question, asked_at, k, outs):
        n = len(self.items)
        if n == 0:
            return []
        o = first_json(outs[0]) if outs else None
        kind = o.get("category") if isinstance(o, dict) and o.get("category") in CATEGORY else "OTHER"
        q = question.lower()
        shown = np.ones(n, bool) if self.p.get("router") == "words" and any(w in q for w in OPENS) else np.array([m.known_to is None for m in self.items], bool)
        if self.known_filter:
            shown &= np.array([m.said_at <= self.at(asked_at) for m in self.items], bool)
        sim = self.V[:n] @ self.sh.embed([question], "query")[0]
        pool = {int(i): float(sim[i]) for i in top(sim, 60, shown)}
        for i in top(self.bm().scores(question)[:n], 20, shown, positive=True):
            pool.setdefault(int(i), 0.75)
        rest = shown & np.array([m.fact["_category"] == kind and i not in pool for i, m in enumerate(self.items)], bool)
        pool.update({int(i): max(float(sim[i]), 0.80) for i in top(sim, 20, rest)})
        pool = dict(sorted(pool.items(), key=lambda x: -x[1])[:20])            # its option without a model that picks 20 of the pool
        back, dropped = looks_back(question), any(p.search(q) for p in _DROPPED_RE)
        if not back:
            old = asked_at - dt.timedelta(days=14)
            pool = {i: v for i, v in pool.items() for f in [self.items[i].fact] if not (f["_event"] and f["_event"] < old and not f["_number"]) and not (f["_retracted"] and not dropped)}
            newest: dict[Any, int] = {}
            for i in sorted(pool, key=lambda i: (self.items[i].said_at, i)):
                newest[self.items[i].fact["_slot"] or i] = i
            pool = {i: v for i, v in pool.items() if newest[self.items[i].fact["_slot"] or i] == i}
        res = []
        for i, v in pool.items():
            m = self.items[i]
            decay, a, floor = CATEGORY[m.fact["_category"]]
            alive = math.exp(-decay * max(0.0, (asked_at - m.said_at).total_seconds() / 3600))
            if m.fact["_event"] and m.fact["_event"] > asked_at:
                alive = max(alive, math.exp(-decay * (m.fact["_event"] - asked_at).total_seconds() / 3600))
            x = a * alive + (1 - a) * v
            if v >= 0.85:
                x = max(x, floor, 0.95 * v if m.fact["_number"] else 0.0)
            res.append((i, x, v))
        return self.pick([(i, x) for i, x, _ in sorted(res, key=lambda r: (-r[1], -r[2]))], k)
