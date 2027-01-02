"""Refinement of UPG-1(a), added after the pooled counts were seen (recorded at the end of plans/PLAN_UPG_MEM.md): the marks of the test by the kind of the question, because a needed note of a past question is an older note
that the newer one does replace, so a mark on it is a correct reading of the pair. Stored answers only. Usage: python3 -B upg_test_kinds.py NEW_FOLDER      writes upg_test_kinds.json and upg_test.csv into NEW_FOLDER (stored copies: results/paper)"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "reading", "MEM-51")
DEST = sys.argv[1]
os.makedirs(DEST, exist_ok=True)
rng = np.random.default_rng(20270101)
R, rows = {}, []
for s, sn in (("validmem", "ValidMem"), ("memora", "Memora")):
    for m, mf, mn in (("q8b", "qwen3-8b", "Qwen3-8B"), ("phi4", "phi-4", "phi-4")):
        C = json.load(open(f"{OUT}/{mf}_{s}/cases.json", encoding="utf-8"))["cases"]
        row = {"set": sn, "model": mn}
        for moment, tag in (("arrive", "a"), ("ask", "q")):
            acc = {}                                                    # what -> unit -> [marked, notes]
            for c in C.values():
                if not c["right"]:
                    continue
                each = {str(k): v for k, v in c["each"][moment]}
                for field in ("outdated", "needed"):
                    what = "outdated" if field == "outdated" else {"now": "current", "past": "older", "other": "unrelated"}[c["kind"]]
                    for p in sorted({i for g in c[field] for i in g}):
                        if p < 20:
                            key = str(c["rows"][p]) if moment == "arrive" else str(p)
                            u = acc.setdefault(what, {}).setdefault(c["cluster"], [0, 0])
                            u[0] += any(float(z) > 0 for _, z in each.get(key, []))
                            u[1] += 1
            for what, per in acc.items():
                A = np.array(list(per.values()), float)
                W = rng.multinomial(len(A), [1 / len(A)] * len(A), size=4000).astype(float) @ A
                k, n = A.sum(0)
                lo, hi = np.quantile(W[:, 0] / np.maximum(W[:, 1], 1), (.025, .975))
                R[f"{m}.{s}.{moment}.{what}"] = {"marked": int(k), "notes": int(n), "share": k / n, "ci": [float(lo), float(hi)]}
                row[f"{tag}_{what}"] = k / n
        rows.append(row)
json.dump(R, open(f"{DEST}/upg_test_kinds.json", "w", encoding="utf-8"), indent=1)
with open(f"{DEST}/upg_test.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, ["set", "model", "a_outdated", "a_current", "a_unrelated", "a_older", "q_outdated", "q_current", "q_unrelated", "q_older"], restval="")
    w.writeheader()
    w.writerows(rows)
for k, v in R.items():
    print(k, v["marked"], v["notes"], round(v["share"], 3))
