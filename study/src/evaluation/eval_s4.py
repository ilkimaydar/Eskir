"""Evaluation of MEM-S4 (Qwen3-4B on 30 present and 30 past questions of the real histories), written before its result is back, by the rules of PLAN_MEM_S4.md. Works on every output folder of run_facts.py (tried on MEM-S1). Runs no model.
1 router: errors with Wilson intervals; "tells them apart" if the upper ends lie below 20 and 50 percent, "does not" if the lower end for past questions lies above 50, else not decided
2 waiting: B minus the better of A and showing all at 17/78 past questions, 2,000 resamples (functions of eval_cpu.py); pays if the interval lies above 0; worth nothing if B and A show the same list for
  every question or if the interval lies below 2 points; else not decided
3 moment: questions whose list differs between D and B, and D minus B; no difference if at most 3 lists differ or if the interval lies inside 5 points; else not decided
4 test: share of pairs marked among facts that had ended when the newer one began and among facts that went on, on arrival and when asked
Usage: python3 -B eval_s4.py <new out.json> <out folder of the run>"""
import collections
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_cpu as E                                                       # noqa: E402

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5
    return [max(0.0, (c - h) / d), min(1.0, (c + h) / d)]


def main():
    out, folder = sys.argv[1], sys.argv[2]
    R = json.load(open(folder + "/result.json", encoding="utf-8")); I = json.load(gzip.open(folder + "/items.json.gz", "rt", encoding="utf-8")); A = json.load(open(folder + "/answers.json", encoding="utf-8"))
    _, model, T, used, _ = E.load(folder); kind = {q: T[q]["kind"] for q in T}; n = collections.Counter(kind.values()); score = collections.defaultdict(dict)
    for k, v in A.items():
        q, rest = "|".join(k.split("|")[:4]), k.split("|")[4:]
        if q in T and rest[0] in ("arrive", "ask", "router"):
            score[q][tuple(rest)] = float(v)
    O = {"model": model, "questions": dict(n), "stamp before the answers": R["stamp"]["made"] < R["answers end"], "answers at the token limit": R["lm"]["cut"]}
    # 1 router
    e1, e2 = sum(score[q]["router",] <= 0 for q in T if kind[q] == "now"), sum(score[q]["router",] > 0 for q in T if kind[q] == "past"); w1, w2 = wilson(e1, n["now"]), wilson(e2, n["past"])
    O["router"] = {"present read as past": [e1, n["now"], *w1], "past read as present": [e2, n["past"], *w2], "verdict": "tells them apart" if w1[1] < .2 and w2[1] < .5 else "does not" if w2[0] > .5 else "not decided"}
    # 2 and 3
    rng, G0 = np.random.default_rng(20261224), E.gains(T, list(T), collections.defaultdict(lambda: 1.0), ("P", "A", "B", "D", "M", "N", "E")); cl = sorted({t["cluster"] for t in T.values()})
    two = lambda G: (lambda f: (f("B") - max(f("A"), 0.0), f("D") - f("B"), f("M") - max(f("A"), 0.0)))(lambda d: (1 - E.MIX) * G[d, "now"] + E.MIX * G[d, "past"])      # noqa: E731
    draws = np.array([two(E.gains(T, list(T), dict(zip(cl, rng.multinomial(len(cl), [1 / len(cl)] * len(cl)))), ("P", "A", "B", "D", "M", "N", "E"))) for _ in range(2000)]) * 100
    lo, hi = np.quantile(draws, .025, 0), np.quantile(draws, .975, 0); now = [100 * x for x in two(G0)]
    differ = lambda a, b: sum(T[q]["list"][a] != T[q]["list"][b] for q in T)                              # noqa: E731
    same = differ("A", "B") == 0
    O["waiting"] = {"points": now[0], "interval": [lo[0], hi[0]], "questions whose list differs from closing at once": differ("A", "B"), "verdict": "pays" if lo[0] > 0 else "worth nothing" if same or hi[0] < 2 else "not decided"}
    O["moment"] = {"questions whose list differs": differ("B", "D"), "points": now[1], "interval": [lo[1], hi[1]], "verdict": "no difference" if differ("B", "D") <= 3 or (lo[1] > -5 and hi[1] < 5) else "not decided"}
    O["waiting, told"] = {"points": now[2], "interval": [lo[2], hi[2]]}
    # 4 test
    t = collections.defaultdict(lambda: [0, 0])
    for q in T:
        x = I[q]
        for k, v in score[q].items():
            if k[0] != "router":
                i, j = map(int, k[1].split(">")); g = t[k[0], "went on" if x["ends"][i] > x["P"][j][0] else "ended"]; g[0] += v > 0; g[1] += 1
    O["test"] = {f"{a}, {b}": v for (a, b), v in sorted(t.items())}
    O["error of the prediction, losses from dialogues"] = {k: v for k, v in R["mean absolute error"].items()}
    O["cells"] = {f"{d}, {k}": {a: E.cell(T, list(T), d, k, used["other sets"])[a] for a in ("measured", "predicted")} for d in "AEBFCD" for k in ("now", "past")}
    O["right with all notes"] = {k: 100 * E.P_right([x for x in T.values() if x["kind"] == k]) for k in ("now", "past")}
    json.dump(O, open(out, "x", encoding="utf-8"), indent=1, default=float); print(json.dumps(O, indent=1, default=float))


if __name__ == "__main__":
    main()
