"""Differences between rows of Table 3 that the text did not print, asked for by a last reading of our text. Runs no model: stored answers of the small check.
 1  marks set on arrival with a language model as router minus closing at once, every set
 2  test when asked minus closing at once, with the time of the question told without error and without a router
 3  why: present questions whose list loses the note they need, on arrival and when asked; how many notes this note is compared with in both cases; how often the test says yes
 4  the choice by the cost model minus showing all notes, mean over 21 shares of past questions, losses from the development sets, all questions that were read; also for the larger model
 5  second reading (a last reading of our text): test and route against marks with the same router and against closing at once; in how many questions two designs differ; in how many questions of Table 3 the router
    ignores the marks; pairs of the real histories, tested and marked at both moments; past questions of the real histories that the designs with and without a list answer rightly
Weights, 17/78 past questions, clusters and resamples as in Table 3 (functions of eval_cpu.py; 2,000 multinomial draws of subjects, cases or persons, seed as in eval_r1.py).
Writes results/contrasts.json. Usage: python3 contrasts.py [FOLDER_OF_RESULTS]"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAVE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "out")
os.makedirs(SAVE, exist_ok=True)
os.chdir(ROOT)
sys.path[:0] = [HERE]
import eval_cpu as E                                        # noqa: E402

RUNS, OUT, SEED = "results/reading", {}, 20261224
SETS = {"real": ["S1"], "real4b": ["S4"], "validmem": ["S2"], "memora": ["S3a", "S3b"]}
GRID = np.arange(21) / 20
R1 = json.load(open("results/reading/MEM-R1/numbers.json", encoding="utf-8"))["numbers"]

for s, runs in SETS.items():
    T, used, cases = {}, None, {}
    for r in runs:
        _, _, t, u, c = E.load(f"{RUNS}/MEM-{r}")
        T.update(t)
        cases.update(c or {})
        used = u                                            # the losses from the development sets are the same in both parts of Memora
    qs = [q for q in T if not T[q]["cal"]]                  # as in the measured column of Table 3
    kinds = collections.Counter(T[q]["kind"] for q in qs)
    lam = kinds["other"] / (kinds["now"] + kinds["past"])
    cl, ds, rng = sorted({T[q]["cluster"] for q in qs}), ["A", "B", "C", "D", "M", "N"], np.random.default_rng(SEED)

    def mix(g, d, pi=E.MIX, lam=lam):
        return 100 * ((1 - pi) * g[d, "now"] + pi * g[d, "past"] + lam * g[d, "other"])

    one = E.gains(T, qs, collections.defaultdict(lambda: 1.0), ds)
    B = [E.gains(T, qs, dict(zip(cl, rng.multinomial(len(cl), [1 / len(cl)] * len(cl)))), ds) for _ in range(2000)]
    for name, a, b in (("marks with the model as router minus closing at once", "B", "A"), ("test when asked minus closing at once", "C", "A"),
                       ("test when asked, told, minus closing at once", "N", "A"), ("test when asked, told, minus marks, told", "N", "M"), ("marks, told, minus closing at once", "M", "A"),
                       ("test and route minus closing at once", "D", "A"), ("test and route minus marks with the model as router", "D", "B")):
        lo, hi = np.quantile([mix(g, a) - mix(g, b) for g in B], [.025, .975])
        OUT[f"{s}: {name}"] = {"value": round(mix(one, a) - mix(one, b), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4), "questions": len(qs),
                                  "other answer": sum(T[q]["right"][a] != T[q]["right"][b] for q in qs), "other list": sum(T[q]["list"][a] != T[q]["list"][b] for q in qs)}
    v = OUT[f"{s}: marks with the model as router minus closing at once"]
    w = R1[{"real": "r1.real.q17", "real4b": "r1.real.q4b", "validmem": "r1.validmem.q17", "memora": "r1.memora.q17"}[s] + ".mark.stored.close"]
    assert abs(v["value"] - w["value"]) < 1e-3 and abs(v["lo"] - w["lo"]) < 1e-3 and abs(v["hi"] - w["hi"]) < 1e-3, (s, v, w)      # the report of MEM-R1 has the same difference with the same draws

    now = [x for x in T.values() if x["kind"] == "now"]     # all present questions that were read, with those behind the own losses
    for d, name in (("A", "on arrival"), ("C", "when asked")):
        OUT[f"{s}: present questions that lose the note they need, test {name}"] = {"value": sum(x["effect"][d] == "h" for x in now), "of": len(now)}
    if cases:
        OUT[f"{s}: questions of Table 3 in which the router ignores the marks"] = {"value": sum(cases[q]["router"] <= 0 for q in qs), "of": len(qs)}
        yes, met = collections.Counter(), collections.defaultdict(list)
        for x in cases.values():
            need = {i for g in x["needed"] for i in g}
            rows = {x["rows"][i] for i in need if i < len(x["rows"])}
            for moment, key, hit in (("on arrival", "arrive", rows), ("when asked", "ask", need)):
                for r, pairs in x["each"][key]:
                    real = [p for p in pairs if p[1] != "-inf"]
                    yes[moment, "of"] += len(real)
                    yes[moment, "yes"] += sum(p[1] > 0 for p in real)
                    if x["kind"] == "now" and r in hit:
                        met[moment].append(len(real))
        for m in ("on arrival", "when asked"):
            OUT[f"{s}: tests {m} that say yes"] = {"value": yes[m, "yes"], "of": yes[m, "of"]}
            OUT[f"{s}: notes that the note a present question needs is compared with, {m}, mean"] = {"value": round(float(np.mean(met[m])), 4), "of": len(met[m])}

    else:                                                   # the real histories: both moments test the same pairs, the list of kinds leaves some relations open
        m = json.load(open(f"{RUNS}/MEM-{runs[0]}/result.json", encoding="utf-8"))["stamp"]["pairs marked"]
        for a, name in (("arrive", "on arrival"), ("ask", "when asked")):
            OUT[f"{s}: pairs tested {name}, marked"] = {"value": round(sum(v["pairs"] * v["marked"] for v in m[a].values())), "of": sum(v["pairs"] for v in m[a].values())}
        past = [q for q in qs if T[q]["kind"] == "past"]
        for name, group in (("with a list", ("E", "F")), ("without a list", ("A", "B", "C", "D"))):
            n = {sum(T[q]["right"][d] for q in past) for d in group}
            assert len(n) == 1, (s, name, n)                # the designs of a group give the same answers
            OUT[f"{s}: past questions answered rightly by the designs {name}"] = {"value": int(n.pop()), "of": len(past)}
        same = [q for q in qs if len({T[q]["right"][d] for d in ("A", "B", "C", "D", "E", "F")}) == 1]
        OUT[f"{s}: questions with the same answer under all six designs"] = {"value": len(same), "of": len(qs)}

    al, D = list(T), E.plans(T)                             # 4: all questions that were read, losses from the development sets
    n = collections.Counter(x["kind"] for x in T.values())
    lm = n["other"] / (n["now"] + n["past"])
    cells = {(d, k): E.cell(T, al, d, k, used["other sets"]) for d in D for k in E.KINDS}
    P, M = ({d: [(1 - pi) * (cells[d, "now"] or {}).get(w, 0) + pi * (cells[d, "past"] or {}).get(w, 0) + lm * (cells[d, "other"] or {}).get(w, 0) for pi in GRID] for d in D} for w in ("predicted", "measured"))
    pick = [max(D, key=lambda d: (round(P[d][i], 9), -D.index(d))) for i in range(21)]      # ties go to the simpler design, show all first
    lead = float(np.mean([M[pick[i]][i] - M["P"][i] for i in range(21)]))
    OUT[f"{s}: choice by the cost model minus showing all notes, mean over 21 shares"] = {"value": round(lead, 4), "questions": len(al), "chosen": dict(collections.Counter(pick))}

json.dump(OUT, open(os.path.join(SAVE, "contrasts.json"), "w", encoding="utf-8"), indent=1)
for k, v in OUT.items():
    print(k, v)
