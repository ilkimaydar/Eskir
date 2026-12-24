"""Intervals for the comparisons of RQ2 and RQ5 that were printed as point values only: 95 percent, bootstrap, from saved answers; no model runs.
 A  our designs: regret of a fixed design minus regret of the design that the cost model chose, mean over 21 shares of past questions and three sets; cases, persons and subjects are drawn
    again within each set, the choice stays as it was made (its losses come from other questions)
 B  published answers of gpt-4o: the same difference with losses from one half of the questions and the score from the other; questions are drawn again as weights before they are halved, so
    that no copy of a question stands on both sides
 C  the 45 ways of StaleBench to store and read: the same with facts, short names, as in the program behind the printed 2.6 points
 E  error of the cost model over the error of constant accuracy, published memories of StaleBench: the facts of the systems are drawn again for all memories together, and the facts behind the
    two losses apart from them, but together for both losses
 F  the same ratio for our own designs: cases, persons and subjects are drawn again, the losses stay as they were used
 D  closing every relation minus closing the relations of the list, in points per question, with the two losses of gpt-4o drawn again; the rates of the 81,888 questions stay fixed
Every point value is computed anew and compared with the printed one before an interval is written. Usage: python3 intervals.py FOLDER_OF_STALEBENCH [FOLDER_OF_RESULTS]      the first is public/stalebench of src/fetch_public.py"""
import csv
import glob
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REPO, SAVE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "out")
os.makedirs(SAVE, exist_ok=True)
os.chdir(ROOT)
sys.path[:0] = [HERE, os.path.join(ROOT, "src", "published"), os.path.join(ROOT, "src", "published_rules")]
import eval_cpu as E                                        # noqa: E402

rng = np.random.default_rng(20261224)
GRID, OUT = np.arange(21) / 20, {}
K = json.load(open("results/paper/values_for_intervals.json", encoding="utf-8"))
printed = lambda k: float(K[k])                    # noqa: E731


def put(name, one, draws, printed_value, slack, unit="points"):
    assert abs(one - printed_value) <= slack, (name, one, printed_value)
    lo, hi = np.quantile(draws, (.025, .975))
    OUT[name] = {"value": round(float(one), 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3), "printed values say": round(float(printed_value), 3), "draws": len(draws), "unit": unit,
                 "share of draws at or below zero": round(float((np.asarray(draws) <= 0).mean()), 4)}


# ---- A
RUNS = {}
for s_ in ("S1", "S2", "S3a", "S3b"):
    s, m, T, used, _ = E.load(f"results/reading/MEM-{s_}")
    if s in RUNS:
        RUNS[s][0].update(T)
        RUNS[s][1]["own"] = E.pooled(RUNS[s][1]["own"], used["own"])
    else:
        RUNS[s] = [T, used]
B = 4000
reg = {}                                                    # design -> list over sets of (one, draws): change against show all, averaged over the shares
for s, (T, used) in RUNS.items():
    PL, qs = E.plans(T), [q for q in T if not T[q]["cal"]]
    cl = sorted({T[q]["cluster"] for q in qs})
    lam = sum(T[q]["kind"] == "other" for q in qs) / max(1, sum(T[q]["kind"] != "other" for q in qs))
    W = np.vstack([np.ones(len(cl)), rng.multinomial(len(cl), [1 / len(cl)] * len(cl), size=B)])
    G = {}
    for k in E.KINDS:
        v = [T[q] for q in qs if T[q]["kind"] == k]
        w = W[:, [cl.index(x["cluster"]) for x in v]] if v else None
        for d in PL:
            G[d, k] = np.zeros(B + 1) if not v else (w @ np.array([x["right"][d] - x["right"]["P"] for x in v])) / np.maximum(w.sum(1), 1e-9)
    M = np.stack([np.outer(G[d, "now"], 1 - GRID) + np.outer(G[d, "past"], GRID) + lam * G[d, "other"][:, None] for d in PL])     # design x draw x share
    best = M.max(0)
    for which in ("own", "other sets"):
        pr = {(d, k): (lambda x: x["predicted"] / 100 if x else 0.0)(E.cell(T, qs, d, k, used[which])) for d in PL for k in E.KINDS}
        pick = np.array([(1 - GRID) * pr[d, "now"] + GRID * pr[d, "past"] + lam * pr[d, "other"] for d in PL]).argmax(0)
        reg.setdefault("chosen, " + which, []).append(100 * (best - M[pick, :, np.arange(21)].T).mean(1))
    for name, d in (("show all notes", "P"), ("close at once", "A")):
        reg.setdefault(name, []).append(100 * (best - M[PL.index(d)]).mean(1))
R = {k: np.mean(v, 0) for k, v in reg.items()}
for name, k in (("chosen, other sets", "h3.chosenother.all"), ("chosen, own", "h3.chosen.all"), ("show all notes", "h3.show.all"), ("close at once", "h3.close.all")):
    assert abs(R[name][0] - printed(k)) < 0.011, (name, R[name][0], printed(k))
for name, a, b, ka, kb in (("own designs: show all minus chosen with losses from other sets", "show all notes", "chosen, other sets", "h3.show.all", "h3.chosenother.all"),
                           ("own designs: show all minus chosen with own losses", "show all notes", "chosen, own", "h3.show.all", "h3.chosen.all"),
                           ("own designs: close at once minus show all", "close at once", "show all notes", "h3.close.all", "h3.show.all")):
    d = R[a] - R[b]
    put(name, d[0], d[1:], printed(ka) - printed(kb), 0.02)
for s, x in zip(RUNS, zip(reg["show all notes"], reg["chosen, other sets"])):
    d = x[0] - x[1]
    OUT[f"the first of these on {s}"] = {"value": round(float(d[0]), 3), "lo": round(float(np.quantile(d[1:], .025)), 3), "hi": round(float(np.quantile(d[1:], .975)), 3)}

# ---- B
rows = {}
for r in csv.DictReader(open("results/paper/gpt4o_rows.csv", encoding="utf-8")):
    rows.setdefault((r["kind"], r["question"]), {})[r["notes"]] = int(r["right"])
pairs = lambda kind, keep: np.array([(v["both sessions"], v["newer session"]) for (k, q), v in sorted(rows.items()) if k == kind and keep(q)], float)     # noqa: E731
U, V = pairs("present", lambda q: True), pairs("past", lambda q: not q.endswith("_abs"))


def halves(n, splits):
    """splits x n, True for the half that gives the losses; both directions are used"""
    m = np.zeros((splits, n), bool)
    for i in range(splits):
        m[i, rng.permutation(n)[: (n + 1) // 2]] = True
    return m


def study(wu, wv, HU, HV):
    """mean regrets over halves for one set of question weights"""
    acc = {}
    for hu, hv in ((HU, HV), (~HU, ~HV)):
        mean = lambda h, w, x: (h * w) @ x / np.maximum((h * w).sum(1), 1e-9)                       # noqa: E731
        b, c = np.maximum(mean(hu, wu, U[:, 1] - U[:, 0]), 0), np.maximum(mean(hv, wv, V[:, 0] - V[:, 1]), 0)
        u, v = [mean(~hu, wu, U[:, i])[:, None] for i in (0, 1)], [mean(~hv, wv, V[:, i])[:, None] for i in (0, 1)]
        show, close, rout = (1 - GRID) * u[0] + GRID * v[0], (1 - GRID) * u[1] + GRID * v[1], (1 - GRID) * u[1] + GRID * v[0]
        best = np.maximum(show, close)
        take = GRID[None, :] < np.divide(b, b + c, out=np.zeros_like(b), where=b + c > 0)[:, None]
        for k, a in (("chosen", np.where(take, close, show)), ("show", show), ("close", close), ("router", rout)):
            acc[k] = acc.get(k, 0) + 50 * (best - a)
    low = GRID <= 0.31
    return {**{k: v.mean() for k, v in acc.items()}, **{k + ".low": v[:, low].mean() for k, v in acc.items()}}


one = study(np.ones(len(U)), np.ones(len(V)), halves(len(U), 6000), halves(len(V), 6000))
draws = []
HU, HV = halves(len(U), 300), halves(len(V), 300)
for _ in range(2000):
    draws.append(study(rng.multinomial(len(U), [1 / len(U)] * len(U)).astype(float), rng.multinomial(len(V), [1 / len(V)] * len(V)).astype(float), HU, HV))
for name, a, b, val in (("gpt-4o: show minus chosen", "show", "chosen", printed("choice.4o.all.show") - printed("choice.4o.all.chosen")),
                        ("gpt-4o: close minus chosen", "close", "chosen", printed("choice.4o.all.close") - printed("choice.4o.all.chosen")),
                        ("gpt-4o, shares up to 30 percent: chosen minus close", "chosen.low", "close.low", printed("choice.4o.low.chosen") - printed("choice.4o.low.close"))):
    put(name, one[a] - one[b], [x[a] - x[b] for x in draws], val, 0.12)
put("gpt-4o: gain of routing without errors over the better of closing and showing", -one["router"], [-x["router"] for x in draws], printed("choice.4o.router"), 0.12)

# ---- C
st = lambda r: "lost" if r["current@5_text"] == 0 else "both" if r["contamination@5_text"] > 0 else "clean"        # noqa: E731
M = {}
for f in sorted(glob.glob(f"{REPO}/results/stalebench_sysreader_*.json")):
    d = json.load(open(f, encoding="utf-8"))
    for pol, arms in d["by_config"]["anchor_free"].items():
        for arm, a in arms.items():
            M.setdefault((pol if "(" not in pol else f"{pol} [{os.path.basename(f)[23:-5]}]", arm), ([st(r) for r in a["retrieval_records"]], np.array([r["correct"] for r in a["readers"]["qwen2.5:14b"]["records"]], float)))
keys = [k for k in M if "oracle" not in k[0] and k[1] != "read_keyed" and not (k[0] == "time-rerank" and k[1] == "as_is")]
bs, br = M["cosine-rag", "as_is"]
orc = M["keep-latest-oracle", "as_is"][1]
z = np.array([i for i in range(150) if bs[i] == "both"])
P = np.array([M[k][1] for k in keys])[:, z]
C, L = (np.array([[x == w for x in M[k][0]] for k in keys], float)[:, z] for w in ("clean", "lost"))
gain = (orc - br)[z]
base = br[z]


def ways(w, H):
    res = []
    for h in (H, ~H):
        a, s = h * w, ~h * w
        A, S = a / np.maximum(a.sum(1, keepdims=True), 1e-9), s / np.maximum(s.sum(1, keepdims=True), 1e-9)
        pr = np.maximum(A @ gain, 0)[:, None] * (A @ C.T) - (A @ base)[:, None] * (A @ L.T)
        m = S @ P.T
        ties = pr >= pr.max(1, keepdims=True) - 1e-12
        chosen = (m * ties).sum(1) / ties.sum(1)
        res.append((m.max(1) - chosen, m.max(1) - S @ base))
    return [100 * float(np.mean([r[i] for r in res])) for i in (0, 1)]


assert len(keys) == int(printed("pub2.pool"))
o = ways(np.ones(len(z)), halves(len(z), 3000))
assert abs(o[0] - printed("pub2.regret.other")) < 0.25, o
H = halves(len(z), 200)
dr = [ways(rng.multinomial(len(z), [1 / len(z)] * len(z)).astype(float), H) for _ in range(2000)]
put("StaleBench, 45 ways: store everything minus chosen", o[1] - o[0], [x[1] - x[0] for x in dr], printed("pub2.regret.show") - printed("pub2.regret.other"), 0.6)

# ---- D
al = pairs("past", lambda q: True)                          # the printed loss c counts all 17 questions
q = {k: printed(k) for k in ("q.all.lost", "q.safe.lost")}
b0, c0 = (U[:, 1] - U[:, 0]).mean(), (al[:, 0] - al[:, 1]).mean()
assert abs(b0 - printed("pub.gpt4o.b")) < 1e-9 and abs(c0 - printed("pub.gpt4o.c")) < 1e-9
n = 20000
bb = (rng.multinomial(len(U), [1 / len(U)] * len(U), size=n) @ (U[:, 1] - U[:, 0])) / len(U)
cc = (rng.multinomial(len(al), [1 / len(al)] * len(al), size=n) @ (al[:, 0] - al[:, 1])) / len(al)
lost = q["q.all.lost"] - q["q.safe.lost"]
more = printed("q.list.ratio") * lost                       # further questions freed: a question that loses its own fact does not count as freed
put("closing: every relation minus the list", 100 * (more * b0 - lost * c0), 100 * (more * bb - lost * cc), 100 * (printed("pub.gpt4o.close.all") - printed("pub.gpt4o.close.safe")), 0.02)
# ---- E
import published_account as PA                              # noqa: E402

table, _ = PA.load(f"{REPO}/results")
facts = PA.facts_of(f"{REPO}/release", PA.patterns(f"{REPO}/stalebench/templama.py"))
cache = {}
with gzip.open(f"{REPO}/release/llm_cache.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["model"] == PA.SEEN:
            cache.setdefault(r["model"], {})[r["prompt"]] = r["text"]
L_, _, _ = PA.made_lists(facts, cache, False)
others = range(150, len(facts))
vb, vc = PA.loss(L_, PA.SEEN, others, "current alone", PA.BOTH), PA.loss(L_, PA.SEEN, others, PA.BOTH, "outdated alone")
B = 10000
WF = np.vstack([np.ones(150), rng.multinomial(150, [1 / 150] * 150, size=B)]).astype(float)
assert len(vb) == len(vc)                                    # both losses come from the same 318 facts, so one draw of the facts serves both
same = rng.multinomial(len(vb), [1 / len(vb)] * len(vb), size=B)
rng.multinomial(len(vb), [1 / len(vb)] * len(vb), size=B)   # an earlier version drew the second loss apart; the draw stays, unused, so that part F keeps its random numbers
lb, lc = (np.concatenate([[v.mean()], (same @ v) / len(v)]) for v in (vb, vc))
err, nil = {}, {}
for (nam, pol, arm, m), v in sorted(table.items()):
    if PA.group(pol, arm) != "tested" or m != PA.SEEN:
        continue
    base = table[nam, PA.BASE, "as_is", m]
    k = base["state"] == "both"
    den = np.maximum(WF @ k, 1e-9)
    d, fr, hi_ = (WF @ (x * k) / den for x in (v["right"] - base["right"], v["state"] == "clean", v["state"] == "lost"))
    g_ = ("system" if pol not in PA.LADDER else "rule", nam)
    err.setdefault(g_, []).append(100 * np.abs(d - (lb * fr - lc * hi_)))
    nil.setdefault(g_, []).append(100 * np.abs(d))


def ratio(sel):
    e, n_ = (np.mean([x for g_, y in t.items() if sel(g_) for x in y], 0) for t in (err, nil))
    return e / n_, len([1 for g_, y in err.items() if sel(g_) for _ in y]), e, n_


for name, sel, count, e_, n_ in (("short names", lambda g_: g_[1] == "short forms", 14, "pub2.short.error", "pub2.short.nothing"), ("full names", lambda g_: g_[1] == "full names", 14, "pub2.full.error", "pub2.full.nothing"),
                                 ("short names, real systems only", lambda g_: g_ == ("system", "short forms"), 10, "pub2.sys.error", "pub2.sys.nothing")):
    r_, c_, e, z_ = ratio(sel)
    assert c_ == count and abs(e[0] - printed(e_)) < 0.01 and abs(z_[0] - printed(n_)) < 0.01, (name, c_, e[0], z_[0])
    put(f"StaleBench, {name}: error over that of constant accuracy", r_[0], r_[1:], printed(e_) / printed(n_), 0.001, "ratio")
    OUT[f"StaleBench, {name}: error over that of constant accuracy"]["share of draws at or above one half"] = round(float((r_[1:] >= 0.5).mean()), 4)
r_, c_, _, _ = ratio(lambda g_: True)
OUT["StaleBench, both names, 28 cells: error over that of constant accuracy"] = {"value": round(float(r_[0]), 3), "lo": round(float(np.quantile(r_[1:], .025)), 3), "hi": round(float(np.quantile(r_[1:], .975)), 3), "cells": c_}

# ---- F
for which, tag in (("other sets", "other"), ("own", "own")):
    e_, z_ = [], []
    for s, (T, used) in RUNS.items():
        qs = [q for q in T if not (which == "own" and T[q]["cal"])]
        cl = sorted({T[q]["cluster"] for q in qs})
        W, LO = np.vstack([np.ones(len(cl)), rng.multinomial(len(cl), [1 / len(cl)] * len(cl), size=4000)]).astype(float), used[which]
        for k in E.KINDS:
            v = [T[q] for q in qs if T[q]["kind"] == k]
            if not v:
                continue
            w = W[:, [cl.index(x["cluster"]) for x in v]]
            den = np.maximum(w.sum(1), 1e-9)
            for d in E.plans(T)[1:]:
                g_, fr, hi_ = ((w @ np.array(x, float)) / den for x in ([x["right"][d] - x["right"]["P"] for x in v], [x["effect"][d] == "f" for x in v], [x["effect"][d] == "h" for x in v]))
                pr = (LO["b"] * fr if k == "now" else 0.0) - {"now": LO["c1"], "past": LO["c"], "other": LO["c0"]}[k] * hi_
                e_.append(100 * np.abs(g_ - pr))
                z_.append(100 * np.abs(g_))
    assert len(e_) == 36
    e_, z_ = np.mean(e_, 0), np.mean(z_, 0)
    assert abs(e_[0] - printed(f"h2.{tag}.error")) < 0.02 and abs(z_[0] - printed(f"h2.{tag}.nothing")) < 0.02, (e_[0], z_[0])
    put(f"own designs, losses {which}: error over that of constant accuracy", e_[0] / z_[0], e_[1:] / z_[1:], printed(f"h2.{tag}.error") / printed(f"h2.{tag}.nothing"), 0.002, "ratio")
    OUT[f"own designs, losses {which}: error over that of constant accuracy"]["share of draws at or above one half"] = round(float((e_[1:] / z_[1:] >= 0.5).mean()), 4)
json.dump(OUT, open(os.path.join(SAVE, "intervals.json"), "w", encoding="utf-8"), indent=1)
for k, v in OUT.items():
    print(k, "|", v)
