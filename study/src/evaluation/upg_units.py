"""Rows behind the sign-flip tests of upg_analyses.py (UPG-3): for every test one row per unit with the weighted share of right answers of both
designs, so that the test can be drawn again. Stored answers only, no language model.
Usage: python3 -B upg_units.py NEW_FOLDER      writes upg_sign_units.csv into NEW_FOLDER (stored copy: results/paper)"""
import collections
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(os.path.dirname(HERE))
RUN = os.path.join(STUDY, "results", "reading", "MEM-51")          # the stored answers and tests of the two larger models
sys.path[:0] = [HERE]
import eval_51 as V                                                   # noqa: E402

DEST = sys.argv[1]
os.makedirs(DEST, exist_ok=True)
PI = 17 / 78
FAM = {"F1": ("B|date rule", "A"), "F2": ("B|with the day", "A"), "F3": ("G", "P"), "F4": ("B|date rule", "P"), "F5": ("D|date rule", "P"), "F6": ("L1", "P")}
FOLDER = {(m, s): f"{RUN}/{mf}_{sf}" for mf, m in V.MOD.items() for sf, s in V.SETS.items()}

rows = []
for m in ("q8b", "phi4"):
    for s in ("real", "validmem", "memora"):
        T = V.load(FOLDER[m, s])[0]
        for f, (a, b) in FAM.items():
            qs = [q for q in T if not T[q]["cal"] and a in T[q]["right"] and b in T[q]["right"]]
            n = collections.Counter(T[q]["kind"] for q in qs)
            wk = {"now": 1 - PI, "past": PI, "other": n["other"] / (n["now"] + n["past"])}
            unit = collections.defaultdict(lambda: [0.0, 0.0])
            for q in qs:
                k = T[q]["kind"]
                u = unit[str(T[q]["cluster"])]
                u[0] += wk[k] * T[q]["right"][a] / n[k]
                u[1] += wk[k] * T[q]["right"][b] / n[k]
            rows += [{"family": f, "set": s, "model": m, "unit": c, "va": repr(100 * v[0]), "vb": repr(100 * v[1])} for c, v in sorted(unit.items())]

with open(f"{DEST}/upg_sign_units.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows")
