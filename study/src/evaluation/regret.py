"""Regret of the choice by the cost model over the share of past questions, for the published answers of gpt-4o. The procedure is that of the baseline step
(src/published/choice_halves.py: losses from one random half of the questions, score on the other, 10,000 halves, both halves in turn); this script keeps the
values at every share and checks that their means are those of his file. No model runs. Usage: python3 regret.py FOLDER_OF_MERGE_ACCOUNTABILITY [FOLDER_OF_RESULTS]"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D, SAVE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "out")
os.makedirs(SAVE, exist_ok=True)
os.chdir(ROOT)
CH = "results/published/choice_halves.json"
FILES = [f"{D}/{n}" for n in ("answers_store_both.jsonl", "answers_invalidated.jsonl", "question_classes.csv")]
A = {c: {r["question_id"]: r for r in map(json.loads, open(f"{D}/answers_{c}.jsonl", encoding="utf-8"))} for c in ("invalidated", "store_both")}
their = {r["question_id"]: r["class"] for r in csv.DictReader(open(FILES[2], encoding="utf-8"))}
ok = lambda i: (bool(A["store_both"][i]["correct"]), bool(A["invalidated"][i]["correct"]))      # noqa: E731
U = np.array([ok(i) for i, k in their.items() if k == "current-value"], float)
V = np.array([ok(i) for i, k in their.items() if k == "lookback" and not i.endswith("_abs")], float)
PI, SPLITS, ROUTERS = np.linspace(0, 1, 21), 10000, (0.0, 0.1, 0.2)
NAMES = ["chosen by the model", "always show", "always close"] + [f"routing, errors {r:g} and {r:g}" for r in ROUTERS]


def simulate(U, V):
    out = {k: np.zeros((SPLITS, len(PI))) for k in NAMES}
    rng = np.random.default_rng(20261224)
    for s in range(SPLITS):
        u, v = rng.permutation(len(U)), rng.permutation(len(V))
        for one, two in ((0, 1), (1, 0)):
            U1, U2, V1, V2 = U[u[one::2]], U[u[two::2]], V[v[one::2]], V[v[two::2]]
            b, c = max(float((U1[:, 1] - U1[:, 0]).mean()), 0.0), max(float((V1[:, 0] - V1[:, 1]).mean()), 0.0)
            show, close = (1 - PI) * U2[:, 0].mean() + PI * V2[:, 0].mean(), (1 - PI) * U2[:, 1].mean() + PI * V2[:, 1].mean()
            best, take = np.maximum(show, close), PI < b / (b + c) if b + c > 0 else np.zeros(len(PI), bool)
            for k, a in (("chosen by the model", np.where(take, close, show)), ("always show", show), ("always close", close)):
                out[k][s] += (best - a) / 2
            for r in ROUTERS:
                a = (1 - PI) * ((1 - r) * U2[:, 1].mean() + r * U2[:, 0].mean()) + PI * ((1 - r) * V2[:, 0].mean() + r * V2[:, 1].mean())
                out[f"routing, errors {r:g} and {r:g}"][s] += (best - a) / 2
    return out


out = simulate(U, V)
E = json.load(open(CH, encoding="utf-8"))["gpt-4o, published"]
assert E["questions"] == {"present": len(U), "past": len(V)}
for k in NAMES:                                             # the same means as in the file that the text cites
    want = E["mean regret over all shares of past questions, points"][k][0]
    assert abs(100 * out[k].mean() - want) < 0.0051, (k, 100 * out[k].mean(), want)
full = {k: 100 * out[k].mean() for k in NAMES}             # T18: the same without the three present questions about something never mentioned
U = np.array([ok(i) for i, k in their.items() if k == "current-value" and not i.endswith("_abs")], float)
few = {k: 100 * v.mean() for k, v in simulate(U, V).items()}
json.dump({"present": len(U), "past": len(V), "means as printed": full, "means without them": few, "largest change of a mean, points": max(abs(full[k] - few[k]) for k in NAMES)}, open(os.path.join(SAVE, "regret_check.json"), "w", encoding="utf-8"), indent=1)
with open(os.path.join(SAVE, "regret.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["design", "past_share", "regret"])
    for k in NAMES:
        for p, x in zip(PI, out[k].mean(0)):
            w.writerow([k, round(float(p), 2), round(100 * float(x), 4)])
print("ok", E["questions"]["present"], "present and", len(V), "past questions; largest regret of the choice at one share", round(100 * float(out["chosen by the model"].mean(0).max()), 2), "at", float(PI[out["chosen by the model"].mean(0).argmax()]))
