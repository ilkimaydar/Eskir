"""Evaluation of the CPU runs (MEM-24 real histories, MEM-27/28 dialogues), written before their results. Reads the unpacked output folders, runs no model.
Usage: python3 -B eval_cpu.py OUT.json FOLDER [FOLDER ...]      a folder holds result.json and rows.tsv (MEM-24) or cases.json (MEM-27, 28); halves of a run are given one after the other
H2 error of the prediction over designs x kinds of question x sets x models, against "nothing changes"; for every cell the error is split into losses (the
   losses of these questions differ from those used), covariance (Statement 1), other changes (the list changed, its state did not, for example if only some
   of the outdated notes are gone); printed beside it: how often that happens
H3 regret: for 21 mixes of present and past questions the design with the best prediction against the best measured one, beside every fixed design; the
   seven mixes up to 30 percent of past questions once more for themselves (the baseline step, choice_halves.py: there the choice is weak)
H4 B minus the better of A and showing all, D minus B, at 22 percent of past questions, with the router of the model and once more if the memory is told whether
   a question looks back (M, N: the lists of A and C for questions that do not, all notes for those that do; lookups, they count in no mean); H5 a cut of 5 percent carried from one dialogue set to the other"""
import collections, csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "reading")]
from qtime.limit import critical_score, loss_allowed, threshold      # noqa: E402

P, SHORT = "P", {"A": "A", "E": "E", "B": "B", "F": "F", "C": "C", "D": "D"}
PLANS, KINDS, MIX = ("P", "A", "E", "B", "F", "C", "D"), ("now", "past", "other"), 17 / 78
def plans(T): return tuple(d for d in PLANS if d in next(iter(T.values()))["right"])                  # the two designs by kind run on the real histories only
rng = np.random.default_rng(20261224)


def load(folder):
    """one table per run: question -> kind, cluster, calibration flag, right and effect by design; and the losses that were used"""
    R = json.load(open(folder + "/result.json", encoding="utf-8")); T = {}
    if os.path.exists(folder + "/rows.tsv"):
        for r in csv.DictReader(open(folder + "/rows.tsv", encoding="utf-8"), delimiter="\t"):
            if r["half"] != "B": continue
            q = T.setdefault(r["id"], {"kind": {"present": "now"}.get(r["kind"], r["kind"]), "cluster": r["id"].split("|")[1], "cal": False, "right": {}, "effect": {}, "list": {}})
            d = P if r["design"] == "all notes" else "L1" if r["design"] == "by rule, for present questions only" else "L2" if r["design"] == "every older note closed by rule" else r["design"][0] if r["design"][1] == " " else r["design"]
            q["right"][d], q["effect"][d], q["list"][d] = float(r["grade"] in ("right", "both")), {"freed": "f", "hidden": "h", "same": "s"}[r["effect"]], r["list"]
        base = R["losses on half A"]["b"]["right with all notes"]
        used = {"own": {**R["stamp"]["losses of half A"], "c1": base, "c0": 0.0, "from": {"now": R["losses on half A"]["b"]["n"], "past": R["losses on half A"]["c"]["n"], "other": 0}}, "other sets": {**R["stamp"]["losses on dialogues"], "c1": base, "c0": 0.0}}
        return "real histories", R["lm"]["model"], given(T), used, None
    C = json.load(open(folder + "/cases.json", encoding="utf-8")); name = {"P show all": P, "L close, by labels": "L2", "L wait, by labels": "L1"}
    ds = [name.get(d, d[0]) for d in C["designs"]]
    for i, x in C["cases"].items():
        if x["right"]:
            T[i] = {"kind": x["kind"], "cluster": x["cluster"], "cal": x["calibration"], "right": dict(zip(ds, map(float, x["right"]))), "effect": dict(zip(ds, x["effect"])), "list": dict(zip(ds, x["keys"]))}
    return R["set"], R["lm"]["model"], given(T), {"own": R["stamps"][1]["losses"], "other sets": R["stamps"][0]["losses"]}, C["cases"]


def given(T):
    """M and N: marks count for every question that does not look back, and the memory is told which these are"""
    for x in T.values():
        for f in ("right", "effect", "list"):
            for new, old in (("M", "A"), ("N", "C")): x[f][new] = x[f][P if x["kind"] == "past" else old]
    return T


def pooled(a, b):
    """losses of a calibration part that came in two halves, weighted by their numbers of questions"""
    n, m = a["from"], b["from"]; w = {"b": "now", "c1": "now", "c": "past", "c0": "other"}
    return {**{x: (a[x] * n[k] + b[x] * m[k]) / max(1, n[k] + m[k]) for x, k in w.items()}, "from": {k: n[k] + m[k] for k in n}}


def cell(T, qs, d, k, L):
    """measured and predicted change in points of design d on questions of kind k, and what the error is made of"""
    v = [T[q] for q in qs if T[q]["kind"] == k]
    if not v: return None
    g = np.array([x["right"][d] - x["right"][P] for x in v]); e = np.array([x["effect"][d] for x in v]); f, h = (e == "f").mean(), (e == "h").mean()
    b, c = L["b"], {"now": L["c1"], "past": L["c"], "other": L["c0"]}[k]; pred = (b * f if k == "now" else 0.0) - c * h
    clean = np.mean([x["right"]["L1"] - x["right"][P] for x in v]) if k == "now" else 0.0                           # the loss b of these questions
    gone = np.mean([x["right"][P] - x["right"]["L2"] for x in v]) if k == "past" else (P_right(v) if k == "now" else c)      # c of these questions; for now: what is lost if nothing is right any more
    model = (clean * f if k == "now" else 0.0) - gone * h
    return {"n": len(v), "measured": 100 * g.mean(), "predicted": 100 * pred, "error": 100 * (g.mean() - pred), "losses": 100 * (model - pred), "covariance": 100 * ((g * (e != "s")).mean() - model), "other changes": 100 * (g * (e == "s")).mean(), "list changed, state not, percent": 100 * float(np.mean([x["effect"][d] == "s" and x["list"][d] != x["list"][P] for x in v])), "p found or hidden": [round(float(f), 4), round(float(h), 4)]}


def P_right(v): return float(np.mean([x["right"][P] for x in v]))


def gains(T, qs, w, ds):
    """measured change by design and kind; w: weight of every cluster"""
    G = {}
    for k in KINDS:
        v = [T[q] for q in qs if T[q]["kind"] == k]; m = np.array([w[x["cluster"]] for x in v], float)
        for d in ds: G[d, k] = float(m @ np.array([x["right"][d] - x["right"][P] for x in v]) / m.sum()) if len(v) and m.sum() else 0.0
    return G


def main():
    out, folders = sys.argv[1], sys.argv[2:]; RUN = {}
    for f in folders:
        s, m, T, used, C = load(f)
        if (s, m) in RUN: RUN[s, m][0].update(T); RUN[s, m][2].update(C or {}); RUN[s, m][1]["own"] = pooled(RUN[s, m][1]["own"], used["own"])      # second half of the same run
        else: RUN[s, m] = [T, used, C or {}]
    REP = {"runs": {f"{s}, {m}": dict(collections.Counter(x["kind"] for x in T.values())) for (s, m), (T, _, _) in RUN.items()}}
    # H2
    for which in ("own", "other sets"):
        cells = {}
        for (s, m), (T, used, _) in RUN.items():
            qs = [q for q in T if not (which == "own" and T[q]["cal"])]
            for d in plans(T)[1:]:
                for k in KINDS:
                    x = cell(T, qs, d, k, used[which])
                    if x: cells[f"{s}, {m}, {d}, {k}"] = {a: round(b, 2) if isinstance(b, float) else b for a, b in x.items()}
        g = lambda key, sel=lambda n: True: float(np.mean([abs(x[key]) for n, x in cells.items() if sel(n)]))       # noqa: E731
        by = {r: {"prediction": round(g("error", lambda n: n.startswith(r)), 2), "nothing changes": round(g("measured", lambda n: n.startswith(r)), 2)} for r in REP["runs"]}
        REP[f"H2, losses: {which}"] = {"mean absolute error, points": round(g("error"), 2), "of 'nothing changes'": round(g("measured"), 2), "ratio": round(g("error") / max(1e-9, g("measured")), 3), "holds (at most one half)": g("error") <= g("measured") / 2, "cells": len(cells), "by run": by,
                                        "mean absolute part": {a: round(g(a), 2) for a in ("losses", "covariance", "other changes")}, "mean covariance, now cells": round(float(np.mean([x["covariance"] for n, x in cells.items() if n.endswith("now")] or [0])), 2), "detail": cells}
    # H3, H4
    grid = np.arange(21) / 20; REG = {}; H4 = {}; total = {}
    for (s, m), (T, used, _) in RUN.items():
        PL = plans(T); many = ("chosen, own losses", "chosen, losses from other sets", *PL); qs = [q for q in T if not T[q]["cal"]]; cl = sorted({T[q]["cluster"] for q in qs}); lam = sum(T[q]["kind"] == "other" for q in qs) / max(1, sum(T[q]["kind"] != "other" for q in qs))
        def curves(G): return np.array([[(1 - p) * G[d, "now"] + p * G[d, "past"] + lam * G[d, "other"] for p in grid] for d in PL])
        pick = {}
        for which in ("own", "other sets"):
            pr = {(d, k): (lambda x: x["predicted"] / 100 if x else 0.0)(cell(T, qs, d, k, used[which])) for d in PL for k in KINDS}
            pick[which] = curves(pr).argmax(0)                                                                      # ties: the first in the order of PLANS, so "show all" and the simpler design win
        def regrets(G):
            M = curves(G); best = M.max(0)
            R = [best - M[pick[w], range(21)] for w in ("own", "other sets")] + [best - M[i] for i in range(len(PL))]
            return [float(r.mean()) for r in R] + [float(r[:7].mean()) for r in R]
        one = regrets(gains(T, qs, collections.defaultdict(lambda: 1.0), PL)); boot, h4 = [], []
        def two(G):
            f = lambda d: (1 - MIX) * G[d, "now"] + MIX * G[d, "past"] + lam * G[d, "other"]                         # noqa: E731
            return [f("B") - max(f("A"), 0.0), f("D") - f("B"), f("M") - max(f("A"), 0.0), f("N") - f("M")]
        for _ in range(2000):
            w = dict(zip(cl, rng.multinomial(len(cl), [1 / len(cl)] * len(cl)))); G = gains(T, qs, w, (*PL, "M", "N")); boot.append(regrets(G)); h4.append(two(G))
        q = lambda v: [round(100 * float(x), 2) for x in np.quantile(v, [.025, .975], axis=0)]                      # noqa: E731
        B_ = np.array(boot); k_ = len(many); REG[f"{s}, {m}"] = {n: [round(100 * one[i], 2), *q(B_[:, i])] for i, n in enumerate(many)}
        REG[f"{s}, {m}"]["mixes up to 30 percent past questions"] = {n: [round(100 * one[k_ + i], 2), *q(B_[:, k_ + i])] for i, n in enumerate(many)}
        REG[f"{s}, {m}"]["design chosen by share of past questions, own losses"] = "".join(PL[i] for i in pick["own"])
        for i, n in enumerate(many): total.setdefault(n, []).append(100 * one[i])
        g4 = two(gains(T, qs, collections.defaultdict(lambda: 1.0), (*PL, "M", "N"))); H4[f"{s}, {m}"] = {n: [round(100 * g4[i], 2), *q(np.array(h4)[:, i])] for i, n in enumerate(("waiting: B minus the better of A and showing all", "seeing: D minus B", "waiting, told whether the question looks back: M minus the better of A and showing all", "seeing, told: N minus M"))}
    REP["H3, mean regret in points over runs"] = {n: round(float(np.mean(v)), 2) for n, v in total.items()}; REP["H3, by run"] = REG
    x = REP["H3, mean regret in points over runs"]; REP["H3 holds"] = x["chosen, own losses"] <= 1 and all(x["chosen, own losses"] <= x[d] for d in PLANS if len(total.get(d, [])) == len(RUN))
    REP["H4, at 22 percent of past questions, points"] = H4
    # H5
    def crit(C, moment, told):
        z = []
        for x in C.values():
            if x["kind"] == "past" if told else x["router"] <= 0: continue                                     # only questions for which marks count
            e = {int(k): max(float(v) for _, v in y) for k, y in x["each"][moment] if y}; score = np.array([e.get(i if moment == "ask" else r, -np.inf) for i, r in enumerate(x["rows"][:20])], float)
            v = critical_score(x["needed"], score, x["shown"])
            if v is not None: z.append(v)
        return z
    REP["H5"] = {}
    for (s, m), (_, _, C) in RUN.items():
        for (s2, m2), (_, _, C2) in RUN.items():
            if C and C2 and m == m2 and s != s2:
                for d, w, told in (("B", "arrive", False), ("D", "ask", False), ("M", "arrive", True), ("N", "ask", True)):
                    a, b = crit(C, w, told), crit(C2, w, told); cut = threshold(a, 0.05); loss = float(np.mean([v > cut for v in b])) if b else 0.0
                    REP["H5"][f"{d}, {m}: cut of {s} used on {s2}"] = {"calibration questions": len(a), "cut": str(round(cut, 3)), "questions": len(b), "lose a needed note": round(loss, 4), "allowed": round(loss_allowed(0.05, len(b)), 4), "holds": loss <= loss_allowed(0.05, len(b))}
    json.dump(REP, open(out, "x", encoding="utf-8"), indent=1, default=float)
    for k, v in REP.items():
        if isinstance(v, dict) and "detail" in v: v = {a: b for a, b in v.items() if a != "detail"}
        print(k, "->", json.dumps(v, default=float)[:1500])


if __name__ == "__main__":
    main()
