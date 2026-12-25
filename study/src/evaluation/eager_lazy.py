"""Data of the figure eager: accuracy of marks set on arrival, of the test when asked and of showing all notes against closing at once, on the four sets of the small check, with the change that the cost model
predicts. Runs no model: stored answers and lists in results/small_check_rows.csv, verdicts of the word rule and scores of the model as
router in results/router_rules.csv. Marks and the test when asked count for a question that the router takes for one about the present, otherwise all notes are shown.
Weights (17/78 past questions, the questions behind the own losses left out), units and draws as in check_table.csv and contrasts.py (2,000 multinomial draws, seed 20261224), so the values and intervals
have to agree with results/contrast_table.csv; the program stops otherwise. Predictions: formula (3) with the losses from the development sets, results/check_losses.csv, prediction of the design minus that of closing.
Writes results/eager_lazy.csv. Usage: python3 eager_lazy.py [FOLDER_OF_RESULTS]"""
import collections
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAVE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "out")
os.makedirs(SAVE, exist_ok=True)
os.chdir(ROOT)
read = lambda n: list(csv.DictReader(open(f"results/paper/{n}", encoding="utf-8")))      # noqa: E731
SETS = [("real histories", "real", "Real histories"), ("real histories, larger model", "real4b", "same, larger model"), ("ValidMem", "validmem", "ValidMem"), ("Memora", "memora", "Memora")]
PI = 17 / 78
Q = collections.defaultdict(dict)
for r in read("small_check_rows.csv"):
    if r["calibration"] == "0":
        Q[r["set"], r["question"]][r["design"]] = {k: int(r[k]) for k in ("right", "cleaned", "lost")} | {"kind": r["kind"], "unit": r["unit"]}
V = {(r["set"], r["question"]): {"rule": r["past_by_word_rule"] == "0", "model": float(r["router_score"]) > 0} for r in read("router_rules.csv") if r["router_score"]}      # read as a question about the present
LOSS = {(r["set"].lower(), r["questions"]): r for r in read("check_losses.csv")}
T = read("contrast_table.csv")
table = lambda what, router, s: next(r for r in T if r["compared"] == what and r["router"] == router)      # noqa: E731
C, OUT = read("check_table.csv"), []
for name, key, label in SETS:
    q = {k[1]: d for k, d in Q.items() if k[0] == name}
    n = collections.Counter(d["show all notes"]["kind"] for d in q.values())
    lam = n["other"] / (n["present"] + n["past"])
    if key == "real4b":                                     # the losses of the larger model on the development dialogues, plan of MEM-S4
        L = {"b": .1532, "c": .3478, "c1": 0.0, "c0": 0.0}
    else:
        x = LOSS[{"real": "real histories"}.get(key, key), "development"]
        L = {k: max(0.0, float(x[k] or 0) / 100) for k in ("b", "c1", "c", "c0")}
    unit = {i: d["show all notes"]["unit"] for i, d in q.items()}
    cl = sorted(set(unit.values()))
    rng = np.random.default_rng(20261224)
    W = np.array([rng.multinomial(len(cl), [1 / len(cl)] * len(cl)) for _ in range(2000)], float)
    pos = {c: i for i, c in enumerate(cl)}

    def pick(i, moment, router):
        d = q[i]
        return d[moment] if router is None or V[name, i][router] else d["show all notes"]

    def value(f, w=None):
        """weighted mean over the three kinds of questions, for one weight or a matrix of weights per unit"""
        out = 0.0
        for kind, share in (("present", 1 - PI), ("past", PI), ("other", lam)):
            ids = [i for i in q if q[i]["show all notes"]["kind"] == kind]
            if ids:
                v = np.array([f(i) for i in ids], float)
                if w is None:
                    out += share * v.mean()
                else:
                    m = w[:, [pos[unit[i]] for i in ids]]
                    s = m.sum(1)
                    out = out + share * np.divide(m @ v, s, out=np.zeros(len(m)), where=s > 0)
        return 100 * out

    def predicted(moment, router):
        g = lambda i: (lambda d: {"present": L["b"] * d["cleaned"] - L["c1"] * d["lost"], "past": -L["c"] * d["lost"], "other": -L["c0"] * d["lost"]}[d["kind"]])(pick(i, moment, router))      # noqa: E731
        return value(g)
    close = lambda i: q[i]["close at once"]["right"]        # noqa: E731
    for group, moment, router, what, how in (("Mark and route", "close at once", "rule", "Marks set on arrival against closing at once", "word rule"), ("Mark and route", "close at once", "model", "Marks set on arrival against closing at once", "language model"),
                                             ("Test and route", "test when asked", "rule", "Test at the question against closing at once", "told"), ("Test and route", "test when asked", "model", "Test at the question against closing at once", "language model"),
                                             ("Show all", "show all notes", None, None, None)):
        d = lambda i: pick(i, moment, router)["right"] - close(i)      # noqa: E731
        m, z = value(d), value(d, W)
        lo, hi = np.quantile(z, [.025, .975])
        if what:                                            # the word rule makes no error on three sets, and on ValidMem it gives the answers of a memory that is told
            t = table(what, how, key)
            assert abs(m - float(t[key])) < 1e-3 and (t[key + "_lo"] == "" and lo == hi == 0 or abs(lo - float(t[key + "_lo"])) < 1e-3 and abs(hi - float(t[key + "_hi"])) < 1e-3), (name, group, router, m, lo, hi, t)
        else:                                               # showing all notes against closing is the row "close at once" of check_table.csv with the other sign; its interval is taken from there, so that figure and table agree
            c = next(r for r in C if r["set"] == key and r["design"].split(",")[0] in ("Close at once", "Four designs without a list"))
            assert abs(m + float(c["meas"])) < 1e-3
            lo, hi = -float(c["hi"]), -float(c["lo"])
        OUT.append({"group": group, "set": label, "router": {"rule": "plain rule", "model": "language model", None: ""}[router], "measured": round(float(m), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4),
                    "predicted": round(float(predicted(moment, router) - predicted("close at once", None)), 4), "questions": len(q), "other_answer": int(sum(d(i) != 0 for i in q))})
with open(os.path.join(SAVE, "eager_lazy.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, list(OUT[0]))
    w.writeheader()
    w.writerows(OUT)
for r in OUT:
    print(r)
