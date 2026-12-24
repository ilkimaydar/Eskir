"""Table 1c: the two values tell more than the property. Usage: python3 make_table1c.py OUT.csv
Rows from MEM-38b (wording of the two values, Wikidata without the filter, a bare year as January) and from MEM-35 (common class P31 or not, careful way)."""
import csv, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", 'facts'); U = json.load(open(H + "/MEM-38b/result.json"))["finer kinds"]; Z = np.load(H + "/MEM-35/subjects.npz"); cols = [str(c) for c in Z["cols"]]; rows = []
NAME = {"P54": "sports team", "P39": "position held", "P108": "employer", "P69": "school", "P127": "owner", "P102": "party"}
for k, v in U.items():
    kind, tag = k.split(" | ")
    if tag == "all keys" and kind.split()[0] in ("P54", "P39") and " " in kind: rows.append([kind.split()[0], NAME[kind.split()[0]], "wording", kind.split(" ", 1)[1], v["pairs"], *[round(100 * x, 1) for x in v["still true"]], "MEM-38b"])
for q in ("P54", "P108", "P69", "P127", "P102"):
    A = Z[q].astype(float); n = len(A); g = np.random.default_rng(12); W = np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(4000)]).astype(float)
    for a, b, name in (("same", "same_still", "both values share a class"), ("other", "other_still", "the values share no class")):
        x, y = A[:, cols.index(a)], A[:, cols.index(b)]; r = (W @ y) / np.maximum(1, W @ x); rows.append([q, NAME[q], "class (P31)", name, int(x.sum()), round(100 * y.sum() / x.sum(), 1), *[round(100 * float(t), 1) for t in np.percentile(r, [2.5, 97.5])], "MEM-35"])
with open(sys.argv[1], "x", newline="", encoding="utf-8") as f: w = csv.writer(f); w.writerow(["property", "relation", "how the values are compared", "old value, then new value", "changes", "still true, percent", "low", "high", "source"]); w.writerows(rows)
for r in rows: print(r)
