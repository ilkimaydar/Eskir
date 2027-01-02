"""Analyses UPG-1 to UPG-7 of plans/PLAN_UPG_MEM.md. Stored answers only, no language model; about three minutes on two processors.
Usage: python3 -B upg_analyses.py NEW_FOLDER [--quick]      writes upg.json and the tables upg_*.csv into NEW_FOLDER (stored copies: results/paper)"""
import collections
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(os.path.dirname(HERE))
RUN = os.path.join(STUDY, "results", "reading", "MEM-51")          # the stored answers and tests of the two larger models
sys.path[:0] = [HERE]
import eval_51 as V                                                   # noqa: E402
import eval_cpu as E                                                  # noqa: E402

RES = sys.argv[1]
os.makedirs(RES, exist_ok=True)
QUICK = "--quick" in sys.argv
SEED, PI, GRID = 20270101, 17 / 78, np.arange(21) / 20
MODELS, SETS = ("q8b", "phi4"), ("real", "validmem", "memora")
MNAME, SNAME = {"q8b": "Qwen3-8B", "phi4": "phi-4"}, {"real": "Real histories", "validmem": "ValidMem", "memora": "Memora"}
FOLDER = {(m, s): f"{RUN}/{mf}_{sf}" for mf, m in V.MOD.items() for sf, s in V.SETS.items()}
POOL = ["P", "A", "B|with the day", "B|date rule", "C", "D|with the day", "D|date rule"]
POOL_PAPER = ["P", "A", "B|with the day", "C", "D|with the day"]
T0 = time.time()
rng = np.random.default_rng(SEED)
D = {}
for m in MODELS:
    for s in SETS:
        T, used, R, Q, drawn = V.load(FOLDER[m, s])
        D[m, s] = {"T": T, "used": used, "R": R, "Q": Q, "drawn": drawn}
OUT = {}
q95 = lambda x: [float(v) for v in np.quantile(x, (.025, .975))]      # noqa: E731


def write(name, rows):
    with open(f"{RES}/{name}", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def say(*a):
    print(f"[{time.time() - T0:6.1f} s]", *a, flush=True)


# ================================================================== UPG-1 components
comp = {"test": {}, "router": {}, "condition": []}
rows = []
for m in MODELS:
    for s in SETS:
        T = D[m, s]["T"]
        if s != "real":
            C = json.load(open(FOLDER[m, s] + "/cases.json", encoding="utf-8"))["cases"]
            for moment in ("arrive", "ask"):
                found = [0, 0]
                false = [0, 0]
                per = collections.defaultdict(lambda: [0, 0, 0, 0])
                for q in T:
                    x = C[q]
                    each = {str(k): v for k, v in x["each"][moment]}
                    for groups, acc, off in ((x["outdated"], found, 0), (x["needed"], false, 2)):
                        for p in sorted({i for g in groups for i in g}):
                            if p >= 20:
                                continue
                            key = str(x["rows"][p]) if moment == "arrive" else str(p)
                            marked = any(float(v) > 0 for _, v in each.get(key, []))
                            acc[0] += marked
                            acc[1] += 1
                            per[x["cluster"]][off] += marked
                            per[x["cluster"]][off + 1] += 1
                A = np.array(list(per.values()), float)
                W = rng.multinomial(len(A), [1 / len(A)] * len(A), size=4000).astype(float) @ A
                comp["test"][f"{m}.{s}.{moment}"] = {"found": found, "false": false, "found_share": found[0] / found[1], "false_share": false[0] / false[1],
                                                     "found_ci": q95(W[:, 0] / np.maximum(W[:, 1], 1)), "false_ci": q95(W[:, 2] / np.maximum(W[:, 3], 1))}
        for r in ("with the day", "date rule"):
            now = [x for x in T.values() if x["kind"] == "now"]
            past = [x for x in T.values() if x["kind"] == "past"]
            r1 = [sum(not x["now"][r] for x in now), len(now)]
            r2 = [sum(x["now"][r] for x in past), len(past)]
            comp["router"][f"{m}.{s}.{r}"] = {"r1": r1, "r2": r2, "r1_share": r1[0] / r1[1], "r2_share": r2[0] / r2[1]}
            b, c = max(D[m, s]["used"]["other sets"]["b"], 0), max(D[m, s]["used"]["other sets"]["c"], 0)
            a1, a2 = r1[0] / r1[1], r2[0] / r2[1]
            bound = a1 * b / (a1 * b + (1 - a2) * c) if a1 * b + (1 - a2) * c > 0 else 0.0
            qs = [q for q in T if not T[q]["cal"]]
            p = V.points(T, qs, [(f"B|{r}", "A")])[0][f"B|{r}", "A"]
            comp["condition"].append({"model": m, "set": s, "router": r, "b": b, "c": c, "r1": a1, "r2": a2, "least_share": bound, "holds": bool(PI >= bound),
                                      "gain": p["value"], "lo": p["lo"], "hi": p["hi"]})
    say("components", m)
for s in SETS:
    for m in MODELS:
        row = {"set": SNAME[s], "model": MNAME[m]}
        for moment, tag in (("arrive", "a"), ("ask", "q")):
            t = comp["test"].get(f"{m}.{s}.{moment}")
            row |= {f"{tag}_found": "" if t is None else t["found_share"], f"{tag}_false": "" if t is None else t["false_share"]}
        for r, tag in (("with the day", "m"), ("date rule", "d")):
            z = comp["router"][f"{m}.{s}.{r}"]
            row |= {f"{tag}_r1": z["r1_share"], f"{tag}_r2": z["r2_share"]}
        rows.append(row)
write("upg_components.csv", rows)
write("upg_condition.csv", [{"set": SNAME[x["set"]], "model": MNAME[x["model"]], "router": "model" if x["router"] == "with the day" else "date rule", "r1": x["r1"], "r2": x["r2"],
                             "least": x["least_share"], "holds": "yes" if x["holds"] else "no", "gain": x["gain"], "lo": x["lo"], "hi": x["hi"]} for x in comp["condition"]])
comp["condition_against"] = [x for x in comp["condition"] if x["holds"] and x["hi"] < 0]
OUT["components"] = comp


# ================================================================== UPG-2 choosing a design at equal budget
def pack(m, s, pool):
    """arrays over the questions of one case"""
    T = D[m, s]["T"]
    ids = list(T)
    units = sorted({T[q]["cluster"] for q in ids})
    u = np.array([units.index(T[q]["cluster"]) for q in ids])
    kind = np.array([E.KINDS.index(T[q]["kind"]) for q in ids])
    right = np.array([[T[q]["right"][d] for d in pool] for q in ids])
    f = np.array([[T[q]["effect"][d] == "f" for d in pool] for q in ids], float)
    h = np.array([[T[q]["effect"][d] == "h" for d in pool] for q in ids], float)
    P = np.array([T[q]["right"]["P"] for q in ids])
    # losses of every question: b on present lists that the labels change, c on past lists from which closing by labels takes the needed note
    b_on = np.array([T[q]["kind"] == "now" and T[q]["effect"]["L1"] == "f" for q in ids])
    b_i = np.array([T[q]["right"]["L1"] - T[q]["right"]["P"] for q in ids]) * b_on
    c_on = np.array([T[q]["kind"] == "past" and T[q]["effect"]["L2"] == "h" for q in ids])
    c_i = np.array([T[q]["right"]["P"] - T[q]["right"]["L2"] for q in ids]) * c_on
    need_sample = np.array([len({T[q]["list"][d] for d in pool}) for q in ids])
    need_cost = np.array([1 + (T[q]["list"]["L1"] != T[q]["list"]["P"] if T[q]["kind"] == "now" else T[q]["list"]["L2"] != T[q]["list"]["P"] if T[q]["kind"] == "past" else 0) for q in ids])
    return {"units": len(units), "u": u, "kind": kind, "right": right, "f": f, "h": h, "P": P, "b_on": b_on, "b": b_i, "c_on": c_on, "c": c_i, "ns": need_sample, "nc": need_cost}


def one_split(X, w_unit, n_values, g):
    """one random split of the units into a calibration and a scoring half; returns for every n the regrets (2 selectors and the reading with pooled rates, over the shares) and the answers needed"""
    perm = g.permutation(X["units"])
    in_cal = np.zeros(X["units"], bool)
    in_cal[perm[: X["units"] // 2]] = True
    w = w_unit[X["u"]]
    cal_q = np.repeat(np.arange(len(w)), np.where(in_cal[X["u"]], w, 0).astype(int))
    sw = np.where(in_cal[X["u"]], 0, w).astype(float)
    kinds = [k for k in range(3) if (X["kind"] == k).any()]
    score = np.zeros((3, X["right"].shape[1]))
    for k in kinds:
        a = sw * (X["kind"] == k)
        if a.sum() == 0:
            return None
        score[k] = a @ (X["right"] - X["P"][:, None]) / a.sum()
    count = np.array([sw[X["kind"] == k].sum() for k in range(3)])
    lam = count[2] / (count[0] + count[1])
    weight = np.vstack([1 - GRID, GRID, np.full(21, lam)])              # 3 x 21
    gain = score.T @ weight                                             # designs x shares
    best = gain.max(0)
    pools = [cal_q[X["kind"][cal_q] == k] for k in range(3)]
    if any(len(pools[k]) == 0 for k in kinds):
        return None
    for v in pools:
        g.shuffle(v)
    frac = np.array([len(v) for v in pools]) / len(cal_q)

    def rates(idx):
        p = np.zeros((4, X["right"].shape[1]))
        if len(idx[0]):
            p[0], p[1] = X["f"][idx[0]].mean(0), X["h"][idx[0]].mean(0)
        if len(idx[1]):
            p[2] = X["h"][idx[1]].mean(0)
        if len(idx[2]):
            p[3] = X["h"][idx[2]].mean(0)
        return p

    full = rates(pools)
    out = {}
    for n in n_values:
        if n == "all":
            idx = pools
        else:
            take = [0, 0, 0]
            for k in kinds:
                take[k] = min(len(pools[k]), max(1, int(round(n * frac[k]))))
            idx = [pools[k][: take[k]] for k in range(3)]
        every = np.concatenate(idx)
        # sample accuracy, weighted by the share (as in pick.py)
        acc = np.zeros((3, X["right"].shape[1]))
        for k in kinds:
            acc[k] = X["right"][idx[k]].mean(0)
        pick_s = (acc.T @ weight).round(9).argmax(0)
        # cost model
        on = idx[0][X["b_on"][idx[0]]]
        b = max(X["b"][on].mean(), 0) if len(on) else 0.0
        on = idx[1][X["c_on"][idx[1]]]
        c = max(X["c"][on].mean(), 0) if len(on) else 0.0
        c1 = X["P"][idx[0]].mean() if len(idx[0]) else 0.0
        c0 = X["P"][idx[2]].mean() if len(idx[2]) else 0.0
        res = []
        for p in (rates(idx), full):
            G = np.outer(b * p[0] - c1 * p[1], 1 - GRID) - np.outer(c * p[2], GRID) - (lam * c0 * p[3])[:, None]
            res.append(G.round(9).argmax(0))
        col = np.arange(21)
        out[n] = (best - gain[pick_s, col], best - gain[res[0], col], best - gain[res[1], col], X["ns"][every].sum(), X["nc"][every].sum(), len(every), best - gain[0, col])
    return out


N_ALL = [4, 8, 12, 24, 48, 96, "all"]
at = int(np.argmin(np.abs(GRID - 0.2)))


def run_budget(pool, splits, boots, per_boot, tag):
    packs = {(m, s): pack(m, s, pool) for m in MODELS for s in SETS}

    def average(w_unit, reps, g):
        acc = {}
        for key, X in packs.items():
            got = []
            while len(got) < reps:
                o = one_split(X, w_unit[key], N_ALL, g)
                if o is not None:
                    got.append(o)
            acc[key] = {n: [np.mean([o[n][i] for o in got], 0) for i in range(7)] for n in N_ALL}
        return acc

    g = np.random.default_rng(SEED + 1)
    ones = {key: np.ones(X["units"], int) for key, X in packs.items()}
    main = average(ones, splits, g)
    say(tag, "point estimates done")

    def interp(x, xs, ys):
        order = np.argsort(xs)
        return float(np.interp(np.log(x), np.log(np.asarray(xs)[order]), np.asarray(ys)[order]))

    def summary(acc):
        R = {}
        for n in N_ALL:
            m = [np.mean([acc[k][n][i] for k in acc], 0) for i in range(7)]
            R[n] = {"sample": 100 * float(m[0].mean()), "cost": 100 * float(m[1].mean()), "cost_pooled": 100 * float(m[2].mean()), "show": 100 * float(m[6].mean()),
                    "answers_sample": float(m[3]), "answers_cost": float(m[4]), "questions": float(m[5])}
        diff = {}
        for n in (48, 96):
            x = R[n]["answers_cost"]
            diff[n] = R[n]["cost"] - interp(x, [R[k]["answers_sample"] for k in N_ALL], [R[k]["sample"] for k in N_ALL])
        return R, diff

    R, diff = summary(main)
    boot = []
    for _ in range(boots):
        w = {key: g.multinomial(X["units"], [1 / X["units"]] * X["units"]) for key, X in packs.items()}
        boot.append(summary(average(w, per_boot, g)))
        if len(boot) % 25 == 0:
            say(tag, "bootstrap", len(boot))
    res = {"n": {str(n): R[n] for n in N_ALL}, "diff_equal_answers": {str(n): {"value": diff[n], "ci": q95([b[1][n] for b in boot])} for n in diff},
           "diff_equal_questions": {str(n): {"value": R[n]["cost"] - R[n]["sample"], "ci": q95([b[0][n]["cost"] - b[0][n]["sample"] for b in boot])} for n in N_ALL},
           "ci": {str(n): {k: q95([b[0][n][k] for b in boot]) for k in ("sample", "cost", "cost_pooled")} for n in N_ALL},
           "by_case": {f"{m}.{s}": {str(n): {"sample": 100 * float(main[m, s][n][0].mean()), "cost": 100 * float(main[m, s][n][1].mean()), "answers_sample": float(main[m, s][n][3]), "answers_cost": float(main[m, s][n][4])} for n in N_ALL} for m, s in main}}
    lo_hi = [res["diff_equal_answers"][k]["ci"] for k in ("48", "96")]
    res["verdict"] = "cheaper" if all(h < 0 for _, h in lo_hi) else "against" if all(l > 0 for l, _ in lo_hi) else "no clear difference"
    return res


OUT["budget"] = {"primary": run_budget(POOL, 200 if QUICK else 4000, 20 if QUICK else 200, 20 if QUICK else 100, "budget, primary pool"),
                 "paper_pool": run_budget(POOL_PAPER, 200 if QUICK else 4000, 20 if QUICK else 200, 20 if QUICK else 100, "budget, paper pool")}
rows = []
for tag, x in OUT["budget"].items():
    for n in N_ALL:
        v = x["n"][str(n)]
        rows.append({"pool": tag, "n": n, "questions": v["questions"], "answers_cost": v["answers_cost"], "answers_sample": v["answers_sample"], "cost": v["cost"], "cost_lo": x["ci"][str(n)]["cost"][0],
                     "cost_hi": x["ci"][str(n)]["cost"][1], "sample": v["sample"], "sample_lo": x["ci"][str(n)]["sample"][0], "sample_hi": x["ci"][str(n)]["sample"][1], "cost_pooled": v["cost_pooled"], "show": v["show"]})
write("upg_budget.csv", rows)
say("budget done", {k: (v["verdict"], {n: (round(d["value"], 2), [round(c, 2) for c in d["ci"]]) for n, d in v["diff_equal_answers"].items()}) for k, v in OUT["budget"].items()})

# ================================================================== UPG-3 multiplicity and what is ruled out
FAM = {"F1": ("B|date rule", "A", "marks with the date rule minus closing at once"), "F2": ("B|with the day", "A", "marks with the model as router minus closing at once"),
       "F3": ("G", "P", "printed marks minus show all"), "F4": ("B|date rule", "P", "marks with the date rule minus show all"), "F5": ("D|date rule", "P", "test and route with the date rule minus show all"),
       "F6": ("L1", "P", "hiding by labels minus show all")}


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
    g = np.random.default_rng(SEED + 2)
    hit, done = 0, 0
    while done < draws:
        k = min(5000, draws - done)
        s = g.integers(0, 2, (k, len(cl))) * 2 - 1
        hit += int((np.abs(s @ unit) >= obs - 1e-12).sum())
        done += k
    return (1 + hit) / (1 + draws)


def holm(p):
    order = np.argsort(p)
    adj, running = np.zeros(len(p)), 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


mult = {}
for f, (a, b, name) in FAM.items():
    cases = []
    for s in SETS:
        for m in MODELS:
            T = D[m, s]["T"]
            qs = [q for q in T if not T[q]["cal"]]
            x = V.points(T, qs, [(a, b)])[0][a, b]
            cases.append({"set": s, "model": m, "value": x["value"], "lo": x["lo"], "hi": x["hi"], "p": sign_flip(T, qs, a, b, 5000 if QUICK else 100000)})
    for c, ad in zip(cases, holm(np.array([c["p"] for c in cases]))):
        c["p_holm"] = float(ad)
    mult[f] = {"name": name, "cases": cases, "interval above zero": sum(c["lo"] > 0 for c in cases), "survive holm, above": sum(c["p_holm"] < 0.05 and c["value"] > 0 for c in cases),
               "interval below zero": sum(c["hi"] < 0 for c in cases), "survive holm, below": sum(c["p_holm"] < 0.05 and c["value"] < 0 for c in cases), "largest upper end": max(c["hi"] for c in cases)}
    say("multiplicity", f, mult[f]["interval above zero"], mult[f]["survive holm, above"], mult[f]["interval below zero"], mult[f]["survive holm, below"], round(mult[f]["largest upper end"], 2))
OUT["multiplicity"] = mult
write("upg_multiplicity.csv", [{"compared": v["name"], "set": SNAME[c["set"]], "model": MNAME[c["model"]], "value": c["value"], "lo": c["lo"], "hi": c["hi"], "p": c["p"], "p_holm": c["p_holm"]} for v in mult.values() for c in v["cases"]])

# ================================================================== UPG-4 share of past questions
share = {}
rows = []
DES4 = ["A", "B|date rule", "B|with the day", "C", "D|date rule", "D|with the day", "L1", "G"]
for m in MODELS:
    for s in SETS:
        T, used = D[m, s]["T"], D[m, s]["used"]
        qs = [q for q in T if not T[q]["cal"]]
        n = collections.Counter(T[q]["kind"] for q in qs)
        lam = n["other"] / (n["now"] + n["past"])
        curve = {}
        for d in DES4:
            v = {k: [q for q in qs if T[q]["kind"] == k and d in T[q]["right"]] for k in E.KINDS}
            meas = {k: float(np.mean([T[q]["right"][d] - T[q]["right"]["P"] for q in v[k]])) if v[k] else 0.0 for k in E.KINDS}
            pred = None
            if d != "G":
                c = {k: E.cell(T, qs, d, k, used["other sets"]) for k in E.KINDS}
                pred = {k: (c[k]["predicted"] / 100 if c[k] else 0.0) for k in E.KINDS}
            curve[d] = {"measured": [100 * ((1 - p) * meas["now"] + p * meas["past"] + lam * meas["other"]) for p in GRID],
                        "predicted": None if pred is None else [100 * ((1 - p) * pred["now"] + p * pred["past"] + lam * pred["other"]) for p in GRID], "by kind": meas}
            for i, p in enumerate(GRID):
                rows.append({"set": s, "model": m, "design": d, "share": round(float(p), 2), "measured": curve[d]["measured"][i], "predicted": "" if pred is None else curve[d]["predicted"][i]})
        # the share at which closing at once stops gaining over showing all, and the share up to which the best of the hiding designs gains
        top = np.max([curve[d]["measured"] for d in ("A", "B|date rule", "B|with the day", "C", "D|date rule", "D|with the day")], 0)
        share[f"{m}.{s}"] = {"curve": curve, "closing pays up to": float(max([p for p, g in zip(GRID, curve["A"]["measured"]) if g > 0], default=-1)),
                             "some hiding gains at": [float(p) for p, g in zip(GRID, top) if g > 0.5], "best hiding gain": [float(x) for x in top]}
OUT["share"] = share
write("upg_share.csv", rows)

# ================================================================== UPG-5 transfer of losses
transfer = {}
for m in MODELS:
    source = {"development": D[m, "real"]["used"]["other sets"]} | {f"own of {s}": D[m, s]["used"]["own"] for s in SETS}
    for s in SETS:
        T = D[m, s]["T"]
        qs = [q for q in T if not T[q]["cal"]]
        for name, L in source.items():
            L = dict(D[m, s]["used"]["other sets"]) if name == "development" else L
            cells = [E.cell(T, qs, d, k, L) for d in E.plans(T)[1:] for k in E.KINDS]
            cells = [c for c in cells if c]
            transfer[f"{m}.{s}.{name}"] = {"error": float(np.mean([abs(c["error"]) for c in cells])), "nothing": float(np.mean([abs(c["measured"]) for c in cells])), "cells": len(cells),
                                           "b": 100 * L["b"], "c": 100 * L["c"]}
OUT["transfer"] = transfer
rows = []
for s in SETS:
    for name in ("development", "own of real", "own of validmem", "own of memora"):
        r = {"set": SNAME[s], "losses": {"development": "development sets", "own of real": "own, real histories", "own of validmem": "own, ValidMem", "own of memora": "own, Memora"}[name]}
        for m in MODELS:
            x = transfer[f"{m}.{s}.{name}"]
            r |= {f"{m}_error": x["error"], f"{m}_ratio": x["error"] / x["nothing"]}
        rows.append(r)
write("upg_transfer.csv", rows)
say("transfer", {k: round(v["error"] / v["nothing"], 2) for k, v in transfer.items()})

# ================================================================== UPG-6 ablation
ABL = [("test at the question, no router", "C", "A", SETS), ("test at the question, date rule", "D|date rule", "B|date rule", SETS), ("test at the question, model as router", "D|with the day", "B|with the day", SETS),
       ("router: date rule", "B|date rule", "A", SETS), ("router: model", "B|with the day", "A", SETS), ("router: true type of question", "B|told", "A", SETS),
       ("printed marks in place of hiding", "G", "B|date rule", SETS), ("only listed kinds, closing at once", "E", "A", ("real",)), ("only listed kinds, mark and route", "F", "B|with the day", ("real",))]
B = 500 if QUICK else 4000
abl = []
for name, a, b, sets_ in ABL:
    g = np.random.default_rng(SEED + 3)
    point, draws = [], []
    for s in sets_:
        T0_ = D["q8b", s]["T"]
        cl = sorted({T0_[q]["cluster"] for q in T0_})
        W = g.multinomial(len(cl), [1 / len(cl)] * len(cl), size=B).astype(float)          # the same draws for both models: they read the same questions
        ix = {c: i for i, c in enumerate(cl)}
        for m in MODELS:
            T = D[m, s]["T"]
            qs = [q for q in T if not T[q]["cal"] and a in T[q]["right"] and b in T[q]["right"]]
            n = collections.Counter(T[q]["kind"] for q in qs)
            lam = n["other"] / (n["now"] + n["past"])
            one, dr = 0.0, np.zeros(B)
            for k, f in (("now", 1 - PI), ("past", PI), ("other", lam)):
                v = [q for q in qs if T[q]["kind"] == k]
                if not v:
                    continue
                S, N = np.zeros(len(cl)), np.zeros(len(cl))
                for q in v:
                    S[ix[T[q]["cluster"]]] += T[q]["right"][a] - T[q]["right"][b]
                    N[ix[T[q]["cluster"]]] += 1
                one += f * S.sum() / N.sum()
                dr += f * (W @ S) / np.maximum(W @ N, 1e-9)
            point.append(100 * one)
            draws.append(100 * dr)
    lo, hi = q95(np.mean(draws, 0))
    abl.append({"component": name, "compared": f"{a} - {b}", "cases": len(point), "value": float(np.mean(point)), "lo": lo, "hi": hi, "least": float(min(point)), "most": float(max(point))})
    say("ablation", name, round(abl[-1]["value"], 2), round(lo, 2), round(hi, 2), round(min(point), 2), round(max(point), 2))
OUT["ablation"] = abl
write("upg_ablation.csv", abl)

# ================================================================== UPG-7 running cost
cost = {}
for m in MODELS:
    acc = {"arrive": [0, 0.0], "ask": [0, 0.0]}
    for s in ("validmem", "memora"):
        R = json.load(open(FOLDER[m, s] + "/result.json", encoding="utf-8"))
        for moment in acc:
            acc[moment][0] += R["tests"][moment]["comparisons"]
            acc[moment][1] += R["tests"][moment]["seconds"]
    t = {k: v[1] / v[0] for k, v in acc.items()}
    cost[m] = {"comparisons": {k: v[0] for k, v in acc.items()}, "seconds": {k: v[1] for k, v in acc.items()}, "per_comparison": t,
               "notes_per_question_at_which_asking_is_cheaper": 20 * 3 * t["ask"] / (3 * t["arrive"]), "engine": R["lm"]["settings"]}
OUT["cost"] = cost
say("cost", {m: (v["per_comparison"], v["notes_per_question_at_which_asking_is_cheaper"]) for m, v in cost.items()})
OUT["quick"] = QUICK
json.dump(OUT, open(f"{RES}/upg_quick.json" if QUICK else f"{RES}/upg.json", "w", encoding="utf-8"), indent=1, default=float)
say("end")
