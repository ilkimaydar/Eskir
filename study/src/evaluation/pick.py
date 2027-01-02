"""Looked at after the runs (1 January 2027), with no plan file: the obvious rival of the cost model, choosing the design by its accuracy on a calibration sample, as Vinayaka does.
Fixed here before the first run: the calibration sample is the questions that gave the own losses (calibration = 1 in results/large_rows.csv: Memora and ValidMem; the real histories have no answers of
the designs on such a sample, so they are left out); scored are the other questions, the same that the cost model's choice is scored on. For each of 21 shares of past questions the rule takes the
design with the highest accuracy on the sample (weighted by the share; other questions by their number per present or past question of the scored set), ties to the simpler design. Designs: those of the
regret of Section S2 (show all, close at once, mark and route and test and route with the model as router, test when asked); a second set adds printed marks and the two plain rules.
No model runs here. A second count with code of its own: second_pick.py.
Usage: python3 -B pick.py NEW_FOLDER      writes pick.json into NEW_FOLDER (stored copy: results/paper)"""
import collections
import csv
import json
import os
import sys

import numpy as np

PAPER = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "paper")
DEST = sys.argv[1]
os.makedirs(DEST, exist_ok=True)
R = list(csv.DictReader(open(f"{PAPER}/large_rows.csv", encoding="utf-8", newline="")))
LJ = json.load(open(f"{PAPER}/large.json", encoding="utf-8"))["h3"]
SETS, MODELS = ("validmem", "memora"), ("q8b", "phi4")
PLAIN = {"P": "right_all", "A": "right_close", "B": "right_mark", "C": "right_asked", "D": "right_asked_route"}          # the order of eval_cpu.PLANS: ties go to the first
MORE = {**PLAIN, "Bd": "right_mark_date", "Bw": "right_mark_word", "Dd": "right_asked_date", "G": "right_printed"}
GRID, PI, B = np.arange(21) / 20, 17 / 78, 4000
rng = np.random.default_rng(20270101)
OUT, reg = {"cases": {}}, collections.defaultdict(list)
for s in SETS:
    units = sorted({r["unit"] for r in R if r["set"] == s})
    W = np.vstack([np.ones(len(units)), rng.multinomial(len(units), [1 / len(units)] * len(units), size=B)]).astype(float)
    for m in MODELS:
        v = [r for r in R if r["set"] == s and r["model"] == m]
        cal, score = [r for r in v if r["calibration"] == "1"], [r for r in v if r["calibration"] == "0"]
        n = collections.Counter(r["kind"] for r in score)
        lam = n["other"] / (n["present"] + n["past"])
        acc = lambda rows, d, k: float(np.mean([int(r[MORE[d]]) for r in rows if r["kind"] == k]))                     # noqa: E731
        mix = lambda rows, d, pi: (1 - pi) * acc(rows, d, "present") + pi * acc(rows, d, "past") + lam * acc(rows, d, "other")      # noqa: E731
        best = np.array([max(mix(score, d, p) for d in PLAIN) for p in GRID])           # the same yardstick for both sets of designs: the best of the plain five
        case = {"calibration": dict(collections.Counter(r["kind"] for r in cal)), "scored": dict(n)}
        for tag, D in (("plain", PLAIN), ("more", MORE)):
            pick = [max(D, key=lambda d: (round(mix(cal, d, p), 9), -list(D).index(d))) for p in GRID]
            here = max(D, key=lambda d: (round(mix(cal, d, PI), 9), -list(D).index(d)))
            case[tag] = {"picked over the shares": pick, "picked at 17/78": here}
            reg[f"rule.{tag}"].append(100 * float(np.mean([b - mix(score, d, p) for b, d, p in zip(best, pick, GRID)])))
            # what the choice at 17/78 gains against showing all, on the scored questions, interval over persons or cases
            G = 0.0
            for k, f in (("present", 1 - PI), ("past", PI), ("other", lam)):
                g, c = np.zeros(len(units)), np.zeros(len(units))
                for r in score:
                    if r["kind"] == k:
                        g[units.index(r["unit"])] += int(r[D[here]]) - int(r["right_all"])
                        c[units.index(r["unit"])] += 1
                G = G + f * (W @ g) / np.maximum(W @ c, 1e-9)
            case[tag] |= {"gain at 17/78": 100 * float(G[0]), "lo": 100 * float(np.quantile(G[1:], .025)), "hi": 100 * float(np.quantile(G[1:], .975))}
        for which in ("own", "other sets"):
            pick = list(LJ[f"designs chosen, {which}, {m}.{s}"])
            reg[f"account.{which}"].append(100 * float(np.mean([b - mix(score, d, p) for b, d, p in zip(best, pick, GRID)])))
        reg["show all"].append(100 * float(np.mean([b - mix(score, "P", p) for b, p in zip(best, GRID)])))
        reg["close at once"].append(100 * float(np.mean([b - mix(score, "A", p) for b, p in zip(best, GRID)])))
        OUT["cases"][f"{m}.{s}"] = case
OUT["regret, mean over four cases and 21 shares"] = {k: float(np.mean(v)) for k, v in reg.items()}
OUT["regret by case"] = {k: dict(zip(OUT["cases"], v)) for k, v in reg.items()}
json.dump(OUT, open(f"{DEST}/pick.json", "w", encoding="utf-8"), indent=1)
for k, v in OUT["cases"].items():
    print(k, v["calibration"], {t: (v[t]["picked at 17/78"], "".join(v[t]["picked over the shares"]), round(v[t]["gain at 17/78"], 3), round(v[t]["lo"], 3), round(v[t]["hi"], 3)) for t in ("plain", "more")})
print({k: round(v, 4) for k, v in OUT["regret, mean over four cases and 21 shares"].items()})
