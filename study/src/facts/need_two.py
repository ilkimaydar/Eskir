"""Two readings of the need, with intervals, and the share on the day, for the ten relations (one file for Fig. 4; asked for by the design step, 2026-12-24T06:06Z).
Rows: unfiltered/out/questions.tsv (MEM-38b, one question per fact in a random month of its life). Every question counts once (finding T14 of the second program,
addendum 10): freed = an outdated fact is shown if nothing is closed, none if every kind is closed, and the question still sees what it asks for. Reading 1: the
question asks for exactly this fact; lost = it is hidden. Reading 2: any value that holds answers it; lost = no value that holds is shown. need = lost / (freed + lost). Usage: python3 need_two.py JOINED_properties.json OUT.csv"""
import collections, csv, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.DictReader(open(H + "/unfiltered/out/questions.tsv"), delimiter="\t")); J = {r["p"]: r for r in json.load(open(sys.argv[1]))}
F = json.load(open(H + "/unfiltered/out/result.json"))["finer kinds"]; day = collections.defaultdict(lambda: [0, 0.0])
for k, v in F.items():
    if k.endswith("| all keys"): d = day[k.split()[0]]; d[0] += v["pairs"]; d[1] += v["pairs"] * v["still true"][0]
N = {"P39": "position held", "P54": "sports team", "P108": "employer", "P69": "school", "P127": "owner", "P102": "party", "P286": "coach", "P35": "head of state", "P6": "head of government", "P488": "chair"}; rng = np.random.default_rng(11); out = []
for p in ["all ten", *N]:
    D = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for r in R:
        if p != "all ten" and r["relation"] != p: continue
        o = 0 < int(r["outdated_rank_rel"]) < 99; lost, none = int(r["own_rank_rel"]) < 99, r["C_right"] == "0"; d = D[(r["subject"])]; d[0] += 1; d[1] += o and not lost; d[2] += lost; d[3] += none; d[4] += o and not none; d[5] += o
    M = np.array(list(D.values()), float); n = len(M); f = lambda s: np.stack([s[..., 2] / (s[..., 1] + s[..., 2]), s[..., 3] / (s[..., 4] + s[..., 3]), (s[..., 2] - s[..., 3]) / np.maximum(1, s[..., 2]), (11 / 61 * s[..., 1] - 9 / 17 * s[..., 2]) / s[..., 0]], -1); B = []
    for _ in range(50): i = rng.integers(0, n, (200, n)); B.append(f(M[i].sum(1)))
    P, C = f(M.sum(0)), np.percentile(np.concatenate(B), [2.5, 97.5], axis=0); q = J.get(p); g = lambda x: round(100 * float(x), 2)
    out.append([p, N.get(p, p), int(M[:, 0].sum()), n, *([g(q["still"] / q["known"]), g(q["ci"][0]), g(q["ci"][1]), g(q["year_long"] / q["known"]), g(day[p][1] / day[p][0])] if q else [""] * 5), *(x for k in range(2) for x in (g(P[k]), g(C[0][k]), g(C[1][k]))), g(P[2]), g(P[3]), g(C[0][3]), g(C[1][3]), int(M[:, 1].sum()), int(M[:, 2].sum()), int(M[:, 3].sum()), int(M[:, 4].sum()), int(M[:, 5].sum())])
    print(out[-1])
with open(sys.argv[2], "x", newline="") as h:
    w = csv.writer(h); w.writerow(["property", "relation", "questions", "subjects", "still true on the day of the change, percent", "day low", "day high", "still true a year later, percent", "still true on the day, same facts and way of counting as the need, percent", "need if exactly this fact is asked for, percent", "need 1 low", "need 1 high",
                                      "need if any value that holds will do, percent", "need 2 low", "need 2 high", "of the questions that lose their fact, percent that still see another value that holds", "gain of closing at once for gpt-4o without past questions, points", "gain low", "gain high", "questions freed that still see their fact", "questions that lose their fact", "questions without a value that holds", "questions freed that still see a value that holds", "questions that lose every outdated fact, whatever else happens"]); w.writerows(out)
