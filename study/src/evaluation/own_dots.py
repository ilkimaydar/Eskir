"""Every cell of our own runs for the figure of predicted against measured changes and for the supplement: set, model, design, kind of question, number, rates, both predictions, measured change with its interval
(cases or persons resampled whole, 10,000 draws). Works with the functions of eval_cpu.py; predictions with losses from other sets use all questions, those with own losses the questions behind the calibration third.
Usage: python3 -B own_dots.py <out.csv> <out folder of a run> [...]"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_cpu as E                                                       # noqa: E402

NAME = {"A": "close at once", "E": "close listed kinds", "B": "mark and route", "F": "mark listed kinds and route", "C": "test when asked", "D": "test and route", "M": "mark, told", "N": "test, told", "L1": "by labels"}
ASKED = {"now": "present", "past": "past", "other": "other"}


def main():
    out, folders, RUN = sys.argv[1], sys.argv[2:], {}
    for f in folders:
        s, m, T, used, C = E.load(f)
        if (s, m) in RUN:
            RUN[s, m][0].update(T); RUN[s, m][1]["own"] = E.pooled(RUN[s, m][1]["own"], used["own"])
        else:
            RUN[s, m] = [T, used]
    rng, rows = np.random.default_rng(20261224), []
    for (s, m), (T, used) in RUN.items():
        for d in [d for d in NAME if d in next(iter(T.values()))["right"]]:
            for k in E.KINDS:
                x, y = E.cell(T, list(T), d, k, used["other sets"]), E.cell(T, [q for q in T if not T[q]["cal"]], d, k, used["own"])
                if not x:
                    continue
                v = [t for t in T.values() if t["kind"] == k]; cl = sorted({t["cluster"] for t in v}); at = {c: i for i, c in enumerate(cl)}
                g, n = np.zeros(len(cl)), np.zeros(len(cl))
                for t in v:
                    g[at[t["cluster"]]] += t["right"][d] - t["right"]["P"]; n[at[t["cluster"]]] += 1
                w = rng.integers(0, len(cl), (10000, len(cl))); b = 100 * g[w].sum(1) / n[w].sum(1)
                rows.append({"set": s, "model": m, "design": NAME[d], "asked": ASKED[k], "n": x["n"], "clusters": len(cl), "freed": x["p found or hidden"][0], "hidden": x["p found or hidden"][1], "predicted, other losses": round(x["predicted"], 2),
                             "measured": round(x["measured"], 2), "lo": round(float(np.quantile(b, .025)), 2), "hi": round(float(np.quantile(b, .975)), 2), "predicted, own losses": round(y["predicted"], 2) if y else "", "measured behind the calibration": round(y["measured"], 2) if y else "", "right with all notes": round(100 * E.P_right(v), 1)})
    with open(out, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "cells ->", out)


if __name__ == "__main__":
    main()
