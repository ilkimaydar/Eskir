"""Additions to runs/published_account.py, written AFTER its first look (2026-12-24T06:42Z) and named so in every use: (1) the choice among all designs, also
those that only change the order; (2) losses calibrated for each naming apart; (3) one table of the systems as they are, for the manuscript.
Usage: python3 -B published_account_more.py <folder results> <folder with published_account.csv> [--boot 10000]"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from published_account import BASE, CLEAN, group, load                      # noqa: E402

rows, _ = load(sys.argv[1]); out = sys.argv[2]; boot = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
rng = np.random.default_rng(20261225); n = 150
H = (np.argsort(rng.random((boot, n)), 1) < n // 2).astype(float); W = 1 - H
m = "qwen2.5:14b"; R = {"note": "computed after the first look at the results of PLAN_PUB2.md; not part of its hypotheses"}
for nam in ("full names", "short forms"):
    base, clean = rows[nam, BASE, "as_is", m], rows[nam, CLEAN, "as_is", m]; c = (base["state"] == "both").astype(float)
    D = [(p, a) for (x, p, a, r) in sorted(rows) if x == nam and r == m and group(p, a) != "labels"]
    g = {d: group(*d) for d in D}
    X = {d: rows[nam, d[0], d[1], m] for d in D}
    mean = lambda w, v: (w @ (v * c)) / (w @ c)                              # noqa: E731
    b, c1 = np.maximum(mean(H, clean["right"] - base["right"]), 0), mean(H, base["right"])
    pred = np.stack([b * mean(W, (X[d]["state"] == "clean").astype(float)) - c1 * mean(W, (X[d]["state"] == "lost").astype(float)) for d in D], 1)
    meas = np.stack([mean(W, X[d]["right"] - base["right"]) for d in D], 1); best = meas.max(1); one = np.arange(boot)
    top = np.stack([mean(W, X[d]["top"]) for d in D], 1); mix = np.stack([mean(W, (X[d]["state"] == "both").astype(float)) for d in D], 1)
    pick = {"by the account": pred.argmax(1), "best current value at rank 1": top.argmax(1), "fewest mixed lists": mix.argmin(1), "store everything": np.full(boot, D.index((BASE, "as_is")))}
    q = lambda v: [round(100 * float(v.mean()), 2), [round(100 * float(np.quantile(v, u)), 2) for u in (0.025, 0.975)]]          # noqa: E731
    first = [i for i, d in enumerate(D) if g[d] == "tested"]
    e, z = np.abs(meas - pred)[:, first].mean(1), np.abs(meas[:, first]).mean(1)
    R[nam] = {"designs in the pool, also those that only change the order": len(D), "regret, points": {k: q(best - meas[one, v]) for k, v in pick.items()}, "own losses, all facts": {"b": round(float(((clean["right"] - base["right"]) * c).sum() / c.sum()), 3), "right with the base (c1)": round(float((base["right"] * c).sum() / c.sum()), 3)},
              "taken most often by rank 1": " / ".join(D[int(np.bincount(pick["best current value at rank 1"]).argmax())]),
              "(B) with losses of this naming only, first list": {"error": round(100 * float(e.mean()), 2), "of 'nothing changes'": round(100 * float(z.mean()), 2), "ratio": round(float(e.mean() / z.mean()), 3)}}
NAME = [("Overwriting above a similarity limit", "reconsolidation", "as_is"), ("Overwriting by exact name", "lexical-key", "as_is"), ("Overwriting by similar name", "fuzzy-rw-key", "as_is"), ("Mem0 0.1.118, writer Qwen2.5-14B", "mem0(qwen2.5:14b) | chroma_01118_run2", "as_is"), ("Mem0 0.1.118, third-person prompt, writer Qwen2.5-14B", "mem0(qwen2.5:14b|third-person) | tp_qwen", "as_is"), ("Mem0 0.1.118, third-person prompt, writer GLM-4.6", "mem0(glm-4.6) | tp_glm", "as_is"),
        ("Mem0 2.0.11, writer Qwen2.5-14B", "mem0(qwen2.5:14b) | chroma_2011_run2", "as_is"), ("Graphiti, as returned", "graphiti(qwen2.5:14b) | graphiti_qwen14b", "as_is"), ("Graphiti, valid edges first", "graphiti(qwen2.5:14b) | graphiti_qwen14b", "valid_first"), ("LangMem, writer Qwen2.5-14B", "langmem(qwen2.5:14b) | langmem_qwen", "as_is"), ("LangMem, writer GLM-4.6", "langmem(glm-4.6) | langmem_glm", "as_is"),
        ("ERASE, rebuilt, writer Qwen2.5-14B", "erase(qwen2.5:14b) | erase_qwen", "as_is"), ("ERASE, rebuilt, writer GLM-4.6", "erase(glm-4.6) | erase_glm", "as_is"), ("One note per name when asked, the freshest", "cosine-rag", "read_keyed_collapsed"), ("One note per name when asked, the oldest", "cosine-rag", "read_keyed_oldest")]
C = {(r["design"], r["arm"], r["naming"]): r for r in csv.DictReader(open(os.path.join(out, "published_account.csv"), encoding="utf-8"))}
with open(os.path.join(out, "table_systems.csv"), "w", newline="", encoding="utf-8") as f:
    keys = ["n", "p1", "p2", "predicted (A)", "measured", "low", "high", "losses", "covariance", "other changes"]; w = csv.writer(f); w.writerow(["memory"] + [f"{x}: {k}" for x in ("full names", "short forms") for k in keys])
    for name, d, a in NAME:
        w.writerow([name] + [C[d, a, x][k] for x in ("full names", "short forms") for k in keys])
json.dump(R, open(os.path.join(out, "published_account_more.json"), "w"), indent=1)
print(json.dumps(R, indent=1)); print(open(os.path.join(out, "table_systems.csv")).read())
