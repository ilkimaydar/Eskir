"""What closing by keys does to the changed pairs in the published stores, store by store, before any ranking (no model runs here).
Same material as published_stores.py: the 78 whole histories of Fortunate Recall for the update questions of LongMemEval (Zenodo 20067778, CC BY
4.0; MEM-17c). Three rules read the same facts with the same slots in the same order: every key has one value (keyed supersession), the published
list of nine relations (post-graph-rag), and the rule by category (Fortunate Recall). For each question with both values stored: is a fact with the
outdated value still open, is one with the current value open?
Usage: python3 -B published_keys.py <stores.json> <longmemeval_oracle.json> <out.json>"""
import collections
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "published_rules")]
from memeval.bench import kind                                               # noqa: E402
from memeval.datasets import longmemeval                                     # noqa: E402
from memeval.embed import Cached, HashEmbedder                               # noqa: E402
from memeval.methods import Shared, build                                    # noqa: E402
from memeval.methods.updates import ingest_many                              # noqa: E402
from memeval.published_facts import ENTRY, PublishedFacts, PublishedTypes    # noqa: E402
from memeval.schema import Session, Turn                                     # noqa: E402
from memeval.scoring import contains                                         # noqa: E402
from published_stores import content, sentences, share                       # noqa: E402

RULES = {"every key has one value": "keyed_supersession", "published list of nine relations": "listed_graphrag", "rule by category": {"name": "typed_fortunate", "dedup": False}}


def main():
    O = json.load(open(sys.argv[1], encoding="utf-8"))
    D, Q = longmemeval(sys.argv[2])
    R = {}
    out = {r: collections.defaultdict(list) for r in RULES}
    closed = collections.Counter()
    for q in Q:
        rows = O["stores"]["longmemeval_s_banks"].get(q.qid)
        if rows is None or kind(q) != "changed" or not q.outdated_values or not q.gold_aliases:
            continue
        F = PublishedFacts({}, [], {})
        by = collections.OrderedDict()
        for r in rows:
            e = dict(zip(O["fields"], r))
            if not str(e["id"]).startswith("raw_"):
                e = {**{k: e.get(k) for k in ENTRY}, "category": O["categories"][e["category"]], "numeric": 0}
                by.setdefault((e["session"], e["day"]), []).append(e)
        ss = [Session(f"s{i}", dt.datetime.fromisoformat(day), (Turn(f"s{i}#0", "user", "x"),)) for i, day in by]
        for s, es in zip(ss, by.values()):
            F.put(s, es)
        turn = {t.tid: t.text for s in D[q.did].sessions for t in s.turns}

        def holds(m, values, other, tids):
            return any(contains(m.text, v) for v in values) and not any(contains(m.text, v) for v in other) and any(len(content(m.text) & content(sentences(turn[t], values))) >= 2 for t in tids)
        for r, spec in RULES.items():
            m = build(spec, Shared(Cached(HashEmbedder()), facts_of=F, conflicts=PublishedTypes(F)))
            ingest_many([m], [ss], m.sh.conflicts)
            open_ = lambda x: x.known_to is None                             # noqa: E731
            closed[r, "facts"] += len(m.items); closed[r, "closed"] += sum(not open_(x) for x in m.items)
            new, old = [x for x in m.items if holds(x, q.gold_aliases, q.outdated_values, q.ids("current"))], [x for x in m.items if holds(x, q.outdated_values, q.gold_aliases, q.ids("superseded"))]
            if new and old:
                n, o = any(open_(x) for x in new), any(open_(x) for x in old)
                for k, v in (("older closed, newer open", n and not o), ("older still open", o), ("newer closed", not n)):
                    out[r][k].append(v)
    for r in RULES:
        R[r] = {"facts closed": round(closed[r, "closed"] / closed[r, "facts"], 4), **{k: share(v) for k, v in out[r].items()}}
        print(r, R[r])
    json.dump(R, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
