"""How often a published memory closes the right and the wrong facts, counted in its own finished stores (no model runs here).
Source: archive of Fortunate Recall (arXiv 2609.10413), Zenodo record 20067778, CC BY 4.0, read by MEM-17c: the stores that GPT-4.1-mini
wrote for the 78 update questions of LongMemEval, once from the evidence sessions alone and once from whole histories (S file).
A fact states a value if it holds it word for word and was made on the day of the evidence session (small file) or shares at least two
content words with the sentence of the evidence turn (both files). Labels: ours (labels/lme_ku_versions.json).
Usage: python3 -B published_stores.py <stores.json from the notebook> <longmemeval_oracle.json> <out.json>"""
import json
import os
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from memeval.bench import kind                                  # noqa: E402
from memeval.datasets import longmemeval                        # noqa: E402
from memeval.scoring import contains                            # noqa: E402
from memeval.text import words                                  # noqa: E402

STOP = set("user users that this with have from they their there about what when where which been were does recently currently just also very more than some into over your".split())


def content(t):
    return {w for w in words(t) if len(w) > 3 and w not in STOP}


def sentences(text, values):
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if any(contains(s, v) for v in values)) or text


def share(v):
    v = np.array(v, float)
    if not len(v):
        return None
    m = v[np.random.default_rng(20261224).integers(0, len(v), (10000, len(v)))].mean(1)
    return {"share": round(float(v.mean()), 4), "ci": [round(float(np.quantile(m, u)), 4) for u in (0.025, 0.975)], "k": int(v.sum()), "n": len(v)}


def main():
    O = json.load(open(sys.argv[1], encoding="utf-8"))
    D, Q = longmemeval(sys.argv[2])
    Q = {q.qid: q for q in Q}
    R = {"source": "zenodo.org/records/20067778, notebook MEM-17c_fr_stores", "facts switched off by category [off, all]": O["counts"]}
    for part, S in O["stores"].items():
        for rule in ("day", "words") if part == "longmemeval_banks" else ("words",):
            out = {k: [] for k in ("both values stored", "older off, newer on", "older still on", "newer off", "older off", "newer stored")}
            lost = []
            for i, rows in S.items():
                q = Q[i]
                if kind(q) != "changed" or not q.outdated_values or not q.gold_aliases:
                    continue
                turn = {t.tid: (t.text, s.when.date().isoformat()) for s in D[q.did].sessions for t in s.turns}
                E = [dict(zip(O["fields"], r)) for r in rows]

                def states(values, other, tids):
                    say = [(content(sentences(turn[t][0], values)), turn[t][1]) for t in tids]
                    return [e for e in E if any(contains(e["text"], v) for v in values) and not any(contains(e["text"], v) for v in other)
                            and any(e["day"] == d if rule == "day" else len(content(e["text"]) & w) >= 2 for w, d in say)]
                new, old = states(q.gold_aliases, q.outdated_values, q.ids("current")), states(q.outdated_values, q.gold_aliases, q.ids("superseded"))
                out["newer stored"].append(bool(new))
                if new and old:
                    n, o = any(e["active"] for e in new), any(e["active"] for e in old)
                    out["both values stored"].append(True)
                    out["older off, newer on"].append(n and not o)
                    out["older still on"].append(o)
                    out["older off"].append(not o)
                    out["newer off"].append(not n)
                    if not n:
                        lost.append([i, q.text[:80]])
                else:
                    out["both values stored"].append(False)
            r = R[f"{part}, {rule}"] = {k: share(v) for k, v in out.items()}
            r["newer value switched off"] = lost
            print(f"\n{part}, facts found by {rule}")
            for k, v in r.items():
                print("  %-26s %s" % (k, v))
    A = {n: {r["question_id"]: r for r in v["rows"]} for n, v in O["answers"].items()}
    print("\nanswers with and without its rules for old facts, same questions")
    for a, b, what in (("frbank_longmemeval_s_results_v2.json", "frbank_longmemeval_s_results.json", "whole histories"), ("frbank_longmemeval_results.json", "longmemeval_no_lifecycle_results.json", "evidence sessions alone")):
        both = sorted(set(A[a]) & set(A[b]))
        groups = {}
        for i in both:
            q = Q[i]
            k = kind(q)
            groups.setdefault({"changed": "now", "earlier": "past"}.get(k, "update questions without a labelled value") if q.qtype == "knowledge-update" else "all other questions", []).append(i)
        for g, ids in sorted(groups.items()):
            w, o = [bool(A[a][i]["hit"]) for i in ids], [bool(A[b][i]["hit"]) for i in ids]
            R[f"answers, {what}, {g}"] = x = {"n": len(ids), "with rules": sum(w), "without": sum(o), "only with": sum(p and not q_ for p, q_ in zip(w, o)), "only without": sum(q_ and not p for p, q_ in zip(w, o))}
            print("  %-24s %-44s %s" % (what, g, x))
    json.dump(R, open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(Counter(kind(Q[i]) for i in O["stores"]["longmemeval_s_banks"]))


if __name__ == "__main__":
    main()
