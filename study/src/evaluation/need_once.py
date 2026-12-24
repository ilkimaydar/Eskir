"""How many of the questions that closing touches need the old fact, each question counted once.
A question is lost if the fact that it asks for is hidden; it is freed if an outdated fact was in view, none is left and it still sees what it asks for. This is the
state "loses every outdated note and keeps what it needs" of the cost model. Before, a question could count as both. Rows: MEM-38b (results/facts/MEM-38b/questions.tsv.gz),
one row per dated question. Checks: the double count equals the table of the run. No model runs. Usage: python3 need_once.py [FOLDER_OF_RESULTS]"""
import collections
import csv
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SAVE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "out")
os.makedirs(SAVE, exist_ok=True)
os.chdir(os.path.dirname(os.path.dirname(HERE)))
ROWS, OLD = "results/facts/MEM-38b/questions.tsv.gz", "results/facts/tables/figure4_need_two_readings.csv"
S = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(7)))
with gzip.open(ROWS, "rt", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        lost, freed, gone = int(r["own_rank_rel"]) < 99, 0 < int(r["outdated_rank_rel"]) < 99, r["C_right"] == "0"
        S[r["relation"]][r["subject"]] += (1, lost, freed, lost and freed, gone, freed and not lost, freed and not gone)
old = {r["property"]: r for r in csv.DictReader(open(OLD, encoding="utf-8"))}
twin = {"P39": "position held", "P54": "team", "P108": "employer", "P69": "school", "P127": "owner", "P102": "party", "P286": "coach", "P488": "chair", "P6": "head of government", "P35": "head of state"}
G = np.random.default_rng(20261224)
out = []
for p in twin:
    A = np.array(list(S[p].values()))
    t = A.sum(0)
    o = old[p]
    assert (int(t[0]), int(t[1]), int(t[2]), int(t[4])) == tuple(int(o[k]) for k in ("questions", "questions that lose their fact", "questions freed", "questions without a value that holds")), p
    assert abs(100 * t[1] / (t[1] + t[2]) - float(o["need if exactly this fact is asked for, percent"])) < 0.006 and abs(100 * t[4] / (t[4] + t[2]) - float(o["need if any value that holds will do, percent"])) < 0.006, p
    W = G.multinomial(len(A), np.full(len(A), 1 / len(A)), size=10000)      # 10,000 resamples of subjects
    R = W @ A
    row = {"relation": p, "questions": int(t[0]), "lost": int(t[1]), "freed": int(t[5]), "both_before": int(t[3]), "no_value_left": int(t[4]), "freed_any": int(t[6])}
    for k, a, b in (("need", 1, 5), ("any", 4, 6)):
        v = R[:, a] / np.maximum(R[:, a] + R[:, b], 1)
        row.update({k: t[a] / (t[a] + t[b]), k + "_lo": np.percentile(v, 2.5), k + "_hi": np.percentile(v, 97.5)})
    out.append(row)
with open(os.path.join(SAVE, "need_once.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows({k: round(float(v), 6) if isinstance(v, float) else v for k, v in r.items()} for r in out)
for r in out:
    print(r["relation"], *(f"{100 * r[k]:.1f}" for k in ("need", "need_lo", "need_hi", "any", "any_lo", "any_hi")), r["lost"], r["freed"], r["both_before"], r["no_value_left"], r["freed_any"])
