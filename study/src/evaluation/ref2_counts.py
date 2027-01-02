"""Counts R1-R4 and R6-R7 of plans/PLAN_REF2_MEM.md. Stored answers only, no language model.
Usage: python3 -B ref2_counts.py NEW_FOLDER STALEBENCH      STALEBENCH: the folder public/stalebench that fetch_public.py has filled; writes ref2.json into NEW_FOLDER
(stored copy: results/paper). Reads results/paper/router.json, upg.json and upg_test_kinds.json."""
import collections
import csv
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(os.path.dirname(HERE))
RUN = os.path.join(STUDY, "results", "reading", "MEM-51")          # the stored answers and tests of the two larger models
PAPER = os.path.join(STUDY, "results", "paper")
sys.path[:0] = [HERE]
import eval_51 as V                                                   # noqa: E402
import eval_cpu as E                                                  # noqa: E402

DEST, REPO = sys.argv[1], sys.argv[2]
os.makedirs(DEST, exist_ok=True)
SEED, PI = 20270102, 17 / 78
MODELS, SETS = ("q8b", "phi4"), ("real", "validmem", "memora")
FOLDER = {(m, s): f"{RUN}/{mf}_{sf}" for mf, m in V.MOD.items() for sf, s in V.SETS.items()}
T0 = time.time()
D = {}
for m in MODELS:
    for s in SETS:
        T, used, R, Q, drawn = V.load(FOLDER[m, s])
        C = json.load(open(FOLDER[m, s] + "/cases.json", encoding="utf-8"))["cases"] if s != "real" else None
        D[m, s] = {"T": T, "used": used, "R": R, "Q": Q, "C": C}
OUT = {}


def say(*a):
    print(f"[{time.time() - T0:6.1f} s]", *a, flush=True)


def made(s, C, q):
    """True: the question was written or derived by the study (real histories and Memora: all; ValidMem: the As-of questions)"""
    return True if s != "validmem" else bool(C[q]["made"])


# ---------------------------------------------------------------- R1 origin of the past questions
R1 = {}
for m in MODELS:
    for s in SETS:
        T, Q, C = D[m, s]["T"], D[m, s]["Q"], D[m, s]["C"]
        for origin in (True, False):
            for cal in (False, True):
                qs = [q for q in T if T[q]["kind"] == "past" and made(s, C, q) == origin and T[q]["cal"] == cal]
                if not qs:
                    continue
                R1[f"{m}.{s}.{'study' if origin else 'authors'}.{'losses' if cal else 'compared'}"] = {
                    "n": len(qs), "date rule takes for past": sum(bool(Q[q]["date rule"]) for q in qs),
                    "model reads as present": sum(Q[q]["with the day"] > 0 for q in qs),
                    "right": {d: int(sum(T[q]["right"][d] for q in qs)) for d in ("P", "A", "B|with the day", "B|date rule", "G") if all(d in T[q]["right"] for q in qs)}}
    # the past questions of ValidMem that its authors wrote, calibration ones included
    T, Q, C = D[m, "validmem"]["T"], D[m, "validmem"]["Q"], D[m, "validmem"]["C"]
    qs = [q for q in T if T[q]["kind"] == "past" and not C[q]["made"]]
    R1[f"{m}.validmem.authors.all"] = {"n": len(qs), "date rule takes for past": sum(bool(Q[q]["date rule"]) for q in qs), "model reads as present": sum(Q[q]["with the day"] > 0 for q in qs),
                                       "right": {d: int(sum(T[q]["right"][d] for q in qs)) for d in ("P", "A", "B|with the day", "B|date rule", "G") if all(d in T[q]["right"] for q in qs)}}
    # marks with the date rule minus closing at once on ValidMem, with every past question (calibration included) and with the compared ones
    now = [q for q in T if T[q]["kind"] == "now" and not T[q]["cal"]]
    oth = [q for q in T if T[q]["kind"] == "other" and not T[q]["cal"]]
    lam = len(oth) / (len(now) + sum(T[q]["kind"] == "past" and not T[q]["cal"] for q in T))
    diff = lambda v: float(np.mean([T[q]["right"]["B|date rule"] - T[q]["right"]["A"] for q in v]))
    for name, past in (("compared past", [q for q in T if T[q]["kind"] == "past" and not T[q]["cal"]]), ("every past", [q for q in T if T[q]["kind"] == "past"])):
        R1[f"{m}.validmem.gain, {name}"] = {"points": 100 * ((1 - PI) * diff(now) + PI * diff(past) + lam * diff(oth)), "past questions": len(past)}
ro = json.load(open(f"{PAPER}/router.json", encoding="utf-8"))
R1["LongMemEval"] = {"past questions": ro["gpt4o.date.past.as_past"]["of"], "date rule takes for past": ro["gpt4o.date.past.as_past"]["value"]}
OUT["R1"] = R1
say("R1", {k: v for k, v in R1.items() if "authors" in k or "gain" in k})


# ---------------------------------------------------------------- R2 comparisons with showing all notes
def sign_flip(T, qs, a, b, draws=100000):
    qs = [q for q in qs if a in T[q]["right"] and b in T[q]["right"]]
    cl = sorted({T[q]["cluster"] for q in qs})
    ix = {c: i for i, c in enumerate(cl)}
    n = collections.Counter(T[q]["kind"] for q in qs)
    lam = n["other"] / (n["now"] + n["past"])
    wk = {"now": 1 - PI, "past": PI, "other": lam}
    unit = np.zeros(len(cl))
    for q in qs:
        k = T[q]["kind"]
        unit[ix[T[q]["cluster"]]] += wk[k] * (T[q]["right"][a] - T[q]["right"][b]) / n[k]
    obs = abs(unit.sum())
    g = np.random.default_rng(SEED)
    hit, done = 0, 0
    while done < draws:
        k = min(5000, draws - done)
        sg = g.integers(0, 2, (k, len(cl))) * 2 - 1
        hit += int((np.abs(sg @ unit) >= obs - 1e-12).sum())
        done += k
    return (1 + hit) / (1 + draws)


def holm(p):
    order = np.argsort(p)
    adj, running = np.zeros(len(p)), 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


FAM = {"close - show": ("A", "P"), "marks model - show": ("B|with the day", "P"), "marks date rule - show": ("B|date rule", "P"), "printed - show": ("G", "P"), "printed - marks date rule": ("G", "B|date rule")}
R2 = {}
for name, (a, b) in FAM.items():
    cases = []
    for s in SETS:
        for m in MODELS:
            T = D[m, s]["T"]
            qs = [q for q in T if not T[q]["cal"]]
            x = V.points(T, qs, [(a, b)])[0][a, b]
            cases.append({"set": s, "model": m, "value": x["value"], "lo": x["lo"], "hi": x["hi"], "p": sign_flip(T, qs, a, b)})
    for c, ad in zip(cases, holm(np.array([c["p"] for c in cases]))):
        c["p_holm"] = float(ad)
    R2[name] = {"cases": cases, "interval above zero": sum(c["lo"] > 0 for c in cases), "interval below zero": sum(c["hi"] < 0 for c in cases),
                "holm above": sum(c["p_holm"] < 0.05 and c["value"] > 0 for c in cases), "holm below": sum(c["p_holm"] < 0.05 and c["value"] < 0 for c in cases)}
    say("R2", name, {k: v for k, v in R2[name].items() if k != "cases"}, [(c["set"], c["model"], round(c["value"], 1), round(c["p_holm"], 3)) for c in cases])
means = {}
for d in ("A", "B|with the day", "B|date rule", "C", "D|with the day", "D|date rule", "G", "L1"):
    v = []
    for s in SETS:
        for m in MODELS:
            T = D[m, s]["T"]
            qs = [q for q in T if not T[q]["cal"] and d in T[q]["right"]]
            v.append(V.points(T, qs, [(d, "P")], draws=2)[0][d, "P"]["value"])
    means[d] = {"mean over six cases": float(np.mean(v)), "cases": v}
R2["mean gain over show all"] = means
OUT["R2"] = R2
say("R2 means", {k: round(v["mean over six cases"], 2) for k, v in means.items()})

# ---------------------------------------------------------------- R3 where the cost model errs
MOMENT = {"A": "arrival", "E": "arrival", "B": "arrival", "F": "arrival", "C": "question", "D": "question"}
cells = []
for which in ("other sets", "own"):
    for (m, s), X in D.items():
        T, used = X["T"], X["used"]
        qs = [q for q in T if not (which == "own" and T[q]["cal"])]
        for d in E.plans(T)[1:]:
            for k in E.KINDS:
                x = E.cell(T, qs, d, k, used[which])
                if x:
                    cells.append({"from": which, "model": m, "set": s, "design": d, "kind": k, **{a: float(x[a]) for a in ("measured", "predicted", "error", "losses", "covariance", "other changes")}})
assert sum(c["from"] == "other sets" for c in cells) == 72


def group(sel):
    v = [c for c in cells if sel(c)]
    m = lambda key, f=np.abs: float(np.mean(f(np.array([c[key] for c in v]))))
    return {"cells": len(v), "measured": m("measured"), "error": m("error"), "ratio": m("error") / m("measured") if m("measured") else None, "signed error": m("error", lambda a: a),
            "losses": m("losses"), "covariance": m("covariance"), "other changes": m("other changes")}


R3 = {}
for which in ("other sets", "own"):
    for k in E.KINDS:
        for mo in ("arrival", "question"):
            R3[f"{which}.{k}.{mo}"] = group(lambda c: c["from"] == which and c["kind"] == k and MOMENT[c["design"]] == mo)
    R3[f"{which}.all"] = group(lambda c: c["from"] == which)
    R3[f"{which}.now"] = group(lambda c: c["from"] == which and c["kind"] == "now")
assert abs(R3["other sets.all"]["error"] / R3["other sets.all"]["measured"] - 0.288) < 0.002 and abs(R3["own.all"]["error"] / R3["own.all"]["measured"] - 0.214) < 0.002
OUT["R3"] = R3
OUT["R3 cells"] = cells
for k, v in R3.items():
    say("R3", k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})

# ---------------------------------------------------------------- R4 small counts
U = json.load(open(f"{PAPER}/upg.json", encoding="utf-8"))
TK = json.load(open(f"{PAPER}/upg_test_kinds.json", encoding="utf-8"))
R4 = {"router condition, least share of past questions, percent": [round(100 * x["least_share"], 2) for x in U["components"]["condition"]]}
R4["compared"] = {s: sum(not D["q8b", s]["T"][q]["cal"] for q in D["q8b", s]["T"]) for s in SETS}
R4["losses"] = {s: sum(D["q8b", s]["T"][q]["cal"] for q in D["q8b", s]["T"]) for s in SETS}
for m in MODELS:
    T = D[m, "memora"]["T"]
    for name, sel in (("compared", lambda q: not T[q]["cal"]), ("all read", lambda q: True)):
        qs = [q for q in T if T[q]["kind"] == "now" and sel(q)]
        cl = sorted({T[q]["cluster"] for q in qs})
        S = np.array([sum(T[q]["right"]["L1"] - T[q]["right"]["P"] for q in qs if T[q]["cluster"] == c) for c in cl], float)
        N_ = np.array([sum(T[q]["cluster"] == c for q in qs) for c in cl], float)
        W = np.random.default_rng(SEED + 3).multinomial(len(cl), [1 / len(cl)] * len(cl), size=10000).astype(float)
        R4[f"b by labels, memora present, {name}, {m}"] = {"n": len(qs), "points": 100 * float(np.mean([T[q]["right"]["L1"] - T[q]["right"]["P"] for q in qs])),
                                                           "interval": [100 * float(v) for v in np.quantile(np.divide(W @ S, W @ N_, out=np.zeros(len(W)), where=W @ N_ > 0), (.025, .975))]}
for k, v in TK.items():
    if k.split(".")[1] == "memora" or k.split(".")[3] in ("current", "unrelated"):
        R4[f"marked, {k}"] = round(100 * v["share"], 1)
cost = {}
for m in MODELS:
    n = {"arrive": [0, 0.0], "ask": [0, 0.0]}
    for s in ("validmem", "memora"):
        R = D[m, s]["R"]
        for moment in n:
            n[moment][0] += R["tests"][moment]["comparisons"]
            n[moment][1] += R["tests"][moment]["seconds"]
    t = {k: v[1] / v[0] for k, v in n.items()}
    # the stored runs tested only labelled notes (S2), so they do not say how many tests a memory would run; only the upper value with 60 tests at the question is given
    cost[m] = {"limit with 60 tests at the question": 20 * 3 * t["ask"] / (3 * t["arrive"])}
R4["cost"] = cost
OUT["R4"] = R4
say("R4", R4)

# ---------------------------------------------------------------- R7 ceiling of hiding
R7 = {}
for s in SETS:
    for m in MODELS:
        T = D[m, s]["T"]
        qs = [q for q in T if T[q]["kind"] == "now" and not T[q]["cal"]]
        diff = np.array([T[q]["right"]["L1"] - T[q]["right"]["P"] for q in qs])
        assert not any(T[q]["effect"]["L1"] == "h" for q in qs), (m, s)
        gains = {}
        for d in ("A", "B|with the day", "B|date rule", "C", "D|with the day", "D|date rule", "L1", "G"):
            qd = [q for q in T if not T[q]["cal"] and d in T[q]["right"]]
            gains[d] = V.points(T, qd, [(d, "P")], draws=2)[0][d, "P"]["value"]
        s_ = float(np.mean(np.maximum(diff, 0)))
        R7[f"{m}.{s}"] = {"present": len(qs), "spoilt by an outdated note, percent": 100 * s_, "helped, percent": 100 * float(np.mean(np.maximum(-diff, 0))), "b by labels": 100 * float(diff.mean()),
                          "ceiling": 100 * (1 - PI) * s_, "ceiling of G, (1-pi) b": 100 * (1 - PI) * float(diff.mean()), "gains": gains,
                          "hiding designs above the ceiling": [d for d, v in gains.items() if d != "G" and v > 100 * (1 - PI) * s_ + 1e-9], "printed above the ceiling": gains["G"] > 100 * (1 - PI) * s_}
        say("R7", m, s, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in R7[f"{m}.{s}"].items() if k != "gains"})
OUT["R7"] = R7

# ---------------------------------------------------------------- R6 StaleBench, choice at an equal number of answers
st = lambda r: "lost" if r["current@5_text"] == 0 else "both" if r["contamination@5_text"] > 0 else "clean"
BASE, CLEAN = "cosine-rag", "keep-latest-oracle"
SEEN = "qwen2.5:14b"
M, RAW = {}, {}
for f in sorted(glob.glob(f"{REPO}/results/stalebench_sysreader_*.json")):
    d = json.load(open(f, encoding="utf-8"))
    for pol, arms in d["by_config"]["anchor_free"].items():
        for arm, a in arms.items():
            key = (pol if "(" not in pol else f"{pol} [{os.path.basename(f)[23:-5]}]", arm)
            if key not in M:
                M[key] = ([st(r) for r in a["retrieval_records"]], np.array([r["correct"] for r in a["readers"][SEEN]["records"]], float))
                RAW[key] = [tuple(sorted((k, str(v)) for k, v in r.items())) for r in a["retrieval_records"]]
keys = [k for k in M if "oracle" not in k[0] and k[1] != "read_keyed" and not (k[0] == "time-rerank" and k[1] == "as_is")]
bs, br = M[BASE, "as_is"]
z = np.array([i for i in range(150) if bs[i] == "both"])
Rm = np.array([M[k][1] for k in keys])[:, z]
Cm, Lm = (np.array([[x == w for x in M[k][0]] for k in keys], float)[:, z] for w in ("clean", "lost"))
gain, base = (M[CLEAN, "as_is"][1] - br)[z], br[z]
distinct = [len({RAW[k][i] for k in keys}) for i in z]
kbar = float(np.mean(distinct))
rng = np.random.default_rng(SEED + 1)
NF = len(z)
HALF = NF // 2


def one(w, calf, scof, n, ns):
    """regret on the scoring facts (weights w) of the two choices; calf: facts of the calibration half, drawn with their multiplicity"""
    pool = np.repeat(calf, w[calf].astype(int))
    if not len(pool):
        return None
    take = rng.choice(pool, size=min(n, len(pool)), replace=False)
    take_s = take[: min(ns, len(take))]
    s = scof
    wsc = w[s]
    if wsc.sum() == 0:
        return None
    m_ = (Rm[:, s] @ wsc) / wsc.sum()
    b = max(gain[take].mean(), 0.0)
    pred = b * Cm[:, take].mean(1) - base[take].mean() * Lm[:, take].mean(1)
    seen = Rm[:, take_s].mean(1)
    out = []
    for x in (pred, seen):
        t = x >= x.max() - 1e-12
        out.append(m_.max() - m_[t].mean())
    out.append(m_.max() - (base[s] @ wsc) / wsc.sum())
    return out


def study(w, splits, n, ns):
    acc, got = np.zeros(3), 0
    while got < splits:
        perm = rng.permutation(NF)
        for calf, scof in ((perm[:HALF], perm[HALF:]), (perm[HALF:], perm[:HALF])):
            r = one(w, calf, scof, n, ns)
            if r is not None:
                acc += r
                got += 1
    return 100 * acc / got


R6 = {"ways": len(keys), "facts": NF, "distinct retrieval measures per fact, mean (lower bound of distinct lists)": kbar, "distinct, min": min(distinct), "distinct, max": max(distinct), "n": {}}
for n in (12, 24, 48, HALF):
    ns = max(1, int(round(2 * n / kbar)))
    point = study(np.ones(NF), 20000, n, ns)
    draws = np.array([study(rng.multinomial(NF, [1 / NF] * NF).astype(float), 60, n, ns) for _ in range(2000)])
    d = draws[:, 0] - draws[:, 1]
    R6["n"][str(n)] = {"sample facts at equal answers": ns, "cost model": float(point[0]), "measured accuracy": float(point[1]), "store everything": float(point[2]),
                       "cost model interval": [float(v) for v in np.quantile(draws[:, 0], (.025, .975))], "measured accuracy interval": [float(v) for v in np.quantile(draws[:, 1], (.025, .975))],
                       "difference": float(point[0] - point[1]), "difference interval": [float(v) for v in np.quantile(d, (.025, .975))]}
    say("R6 n", n, R6["n"][str(n)])
lo_hi = [R6["n"][str(n)]["difference interval"] for n in (24, 48)]
R6["verdict"] = "cheaper" if all(h < 0 for _, h in lo_hi) else "against" if all(l > 0 for l, _ in lo_hi) else "no clear difference"
OUT["R6"] = R6
say("R6", {k: v for k, v in R6.items() if k != "n"})
json.dump(OUT, open(f"{DEST}/ref2.json", "w", encoding="utf-8"), indent=1, default=float)
say("end")
