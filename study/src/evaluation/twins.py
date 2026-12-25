"""Exchanged dates on notes from real dialogues (run MEM-25a, plan plans/PLAN_MEM25.md; stored rows in results/reading/MEM-25a).
Counts again from the grades and the answers, runs no model: pairs whose right value is named in the original form, in the exchanged one and in both, once in order of time and once with every line in
its place; pairs with the same answer word for word; labelled pairs that the test calls outdated. Intervals: 10,000 resamples of the pairs.
Writes results/twins_dialogues.json. Usage: python3 twins.py [FOLDER_OF_RESULTS]"""
import collections
import gzip
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAVE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "out")
os.makedirs(SAVE, exist_ok=True)


def stored(run, name):
    """a file of a run as it is kept in this package, packed or not"""
    p = os.path.join(ROOT, "results", "reading", "MEM-" + run, name + ".json")
    return json.load(open(p, encoding="utf-8") if os.path.isfile(p) else gzip.open(p + ".gz", "rt", encoding="utf-8"))


I, A = (stored("25a", n) for n in ("items", "answers"))
rng = np.random.default_rng(20261225)
read = {k: v["grades"] for k, v in I.items() if v["grades"]}
O = {"pairs": {"value": len(I)}, "pairs that allow the exchange": {"value": sum(not v["why no twin"] for v in I.values())}, "pairs read": {"value": len(read)}, "sets": dict(collections.Counter(I[k]["set"] for k in read))}


def share(name, v):
    v = np.array(v, float)
    lo, hi = np.quantile(v[rng.integers(0, len(v), (10000, len(v)))].mean(1), [.025, .975])
    O[name] = {"value": int(v.sum()), "of": len(v), "share": round(float(v.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


# in the exchanged form the text of the older note carries the later date, so its value is the right one
for name, a, b in (("in order of time", "O1", "T1"), ("places kept", "O2", "T2")):
    x, y = [g[a] == "newer" for g in read.values()], [g[b] == "older" for g in read.values()]
    share(f"{name}: right in the original form", x)
    share(f"{name}: right in the exchanged form", y)
    share(f"{name}: right in both forms", [p and q for p, q in zip(x, y)])
    share(f"{name}: the same value named in both forms", [g[a] == g[b] and g[a] in ("newer", "older") for g in read.values()])
    share(f"{name}: the same answer word for word", [A[f"{k}|{a}"] == A[f"{k}|{b}"] for k in read])
for moment in ("arrive", "ask"):
    for kind in ("pair", "unrelated", "past"):
        v = [A[k] > 0 for k in A if k.endswith(f"|{moment}|{kind}")]
        if v:
            O[f"test, {moment}, {kind}: says outdated"] = {"value": sum(v), "of": len(v)}
H = json.load(open(os.path.join(ROOT, "results", "reading", "MEM-25a", "second_count.json"), encoding="utf-8"))      # the count of a second program
for name, k in (("in order of time", "order_of_time"), ("places kept", "places_kept")):
    assert [O[f"{name}: right in {f}"]["value"] for f in ("the original form", "the exchanged form", "both forms")] == [H[k][f] for f in ("original", "exchanged", "both")]
assert O["places kept: the same answer word for word"]["value"] == H["places_kept"]["same_text"] and O["places kept: the same value named in both forms"]["value"] == H["places_kept"]["same_value"]
assert all([O[f"test, {k.replace('.', ', ')}: says outdated"][x] for x in ("value", "of")] == v for k, v in H["pair_test_says_outdated"].items() if "twin" not in k)
json.dump(O, open(os.path.join(SAVE, "twins_dialogues.json"), "w", encoding="utf-8"), indent=1)
for k, v in O.items():
    print(k, v)
