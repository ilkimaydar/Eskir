"""The threshold b/(b + c) of our own reading model with its interval, and the limit on the share of old facts that still hold at 17 of 78 past questions, from the marked answers of the package.
b is the mean of LongMemEval and BEAM with equal weights, c comes from the past questions of LongMemEval without those whose old value grows with the calendar. The three groups of questions are drawn
again independently, 20,000 times; a loss below zero counts as zero. Also counted: how many answers had been cut and what the second reading changed.
Usage: python3 -B threshold_own.py qwen3-1.7b OUT.json"""
import csv
import json
import os
import sys

import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "losses")


def answers(name):
    with open(os.path.join(RES, name), encoding="utf-8", newline="") as f:
        return {(r["set"], r["question"], r["list"]): r["grade"] for r in csv.DictReader(f)}


def main():
    reader, out = sys.argv[1:3]
    had, first = answers(f"answers_{reader}.csv"), answers(f"answers_{reader}_first_reading.csv")
    L = json.load(open(os.path.join(RES, f"losses_{reader}.json"), encoding="utf-8"))["losses"]
    right, gone = {k: v == "right" for k, v in had.items()}, set(L["c"]["left out, the old value grows with the calendar"])
    ids = lambda s: sorted({k[1] for k in right if k[0] == s and not (s.endswith("past") and k[1] in gone)})      # noqa: E731
    pair = lambda s, one, two: np.array([float(right[s, i, one]) - float(right[s, i, two]) for i in ids(s) if (s, i, one) in right and (s, i, two) in right])      # noqa: E731
    u, w, v = pair("LongMemEval", "needed", "both"), pair("BEAM", "needed", "both"), pair("LongMemEval, past", "both", "outdated")
    b, c = (u.mean() + w.mean()) / 2, v.mean()
    assert abs(b - L["b"]["mean, equal weights"]["value"]) < 1e-4 and abs(c - L["c"]["LongMemEval, past"]["value"]) < 1e-4 and len(v) == L["c"]["LongMemEval, past"]["n"]
    G, N, pi = np.random.default_rng(20261224), 20000, 17 / 78
    m = lambda x: x[G.integers(0, len(x), (N, len(x)))].mean(1)             # noqa: E731
    B, C = np.maximum((m(u) + m(w)) / 2, 0), np.maximum(m(v), 0)
    T = np.where(B + C > 0, B / np.maximum(B + C, 1e-12), 0); lim = lambda t: (t - pi) / (1 - pi); e = lambda x: [float(z) for z in np.percentile(x, [2.5, 97.5])]      # noqa: E731
    r = {"reader": reader, "questions": {"LongMemEval": len(u), "BEAM": len(w), "LongMemEval, past": len(v)}, "b": float(b), "b interval": e(B), "c": float(c), "c interval": e(C), "threshold": float(b / (b + c)), "threshold interval": e(T),
         "share of past questions": pi, "limit": float(lim(b / (b + c))), "limit interval": e(lim(T)), "answers read a second time with more tokens": len(first), "of these with another mark": sum(first[k] != had[k] for k in first)}
    with open(out, "x", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
