"""The run with two larger models (MEM-51: Qwen3-8B and phi-4, all drawn questions); no model runs here.
Reads results/reading/MEM-51 (rules: plans/PLAN_SEALED_AMENDMENT_3.md, fixed before the run) and its numbers.json, whose values are computed anew and compared.
Writes results/large.json (losses with intervals, rates, answers of the tests, errors of the cost model with intervals, regret of the choice with intervals, right answers by kind of question),
results/large_table.csv (every design against showing all notes), results/large_contrasts.csv (the differences that the text names), results/large_eager.csv (Fig. 7).
Intervals: 95 percent, bootstrap over subjects, cases or persons; both models read the same questions, so they share the draws. Usage: python3 -B large.py FOLDER"""
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAVE = os.path.abspath(sys.argv[1])
os.makedirs(SAVE, exist_ok=True)
os.chdir(ROOT)
sys.path[:0] = [HERE]
import eval_51 as V                                         # noqa: E402
import eval_cpu as E                                        # noqa: E402

RUN = "results/reading/MEM-51"
N = json.load(open(f"{RUN}/numbers.json", encoding="utf-8"))["numbers"]
MODELS, SETS = ("q8b", "phi4"), ("real", "validmem", "memora")
GRID, B = np.arange(21) / 20, 4000
rng = np.random.default_rng(20261225)
OUT = {"run": RUN, "losses": {}, "rates": {}, "tests": {}, "right": {}, "h2": {}, "h3": {}, "questions": {}}
D = {(m, s): V.load(f"{RUN}/{mf}_{sf}")[:4] for mf, m in V.MOD.items() for sf, s in V.SETS.items()}
q95 = lambda x: [round(float(v), 3) for v in np.quantile(x, (.025, .975))]      # noqa: E731

# ---- questions, right answers, losses, rates
for s in SETS:
    a, b = D["q8b", s][0], D["phi4", s][0]
    assert set(a) == set(b) and all(a[q]["kind"] == b[q]["kind"] and a[q]["cal"] == b[q]["cal"] for q in a)
    OUT["questions"][s] = {"all": dict(collections.Counter(x["kind"] for x in a.values())), "without those that gave own losses": dict(collections.Counter(x["kind"] for x in a.values() if not x["cal"]))}
for (m, s), (T, used, R, Q) in D.items():
    OUT["losses"][f"{m}.{s}"] = {w: {k: round(100 * used[w][k], 2) for k in ("b", "c", "c1", "c0")} | ({"from": used[w]["from"]} if "from" in used[w] and isinstance(used[w]["from"], dict) else {}) for w in ("own", "other sets")}
    for k in E.KINDS:
        v = [x for x in T.values() if x["kind"] == k]
        if not v:
            continue
        OUT["right"][f"{m}.{s}.{k}"] = {d: round(100 * float(np.mean([x["right"][d] for x in v if d in x["right"]])), 1) for d in ("P", "A", "G", "B|date rule") if any(d in x["right"] for x in v)} | {"n": len(v)}
        OUT["rates"][f"{m}.{s}.{k}"] = {d: {e: round(float(np.mean([x["effect"][d] == e for x in v])), 3) for e in "fh"} for d in ("A", "C", "B|date rule")}
# ---- losses on the development sets with intervals
for mf, m in V.MOD.items():
    a = json.load(open(f"{RUN}/{mf}_losses/answers.json", encoding="utf-8"))
    r = json.load(open(f"{RUN}/{mf}_losses/result.json", encoding="utf-8"))
    L = list(r["losses"].values())[0]
    OUT["losses"][f"{m}.development"] = {k: round(100 * L[k], 2) for k in ("b", "c", "c1", "c0")} | {"by set": r["by set"]}
    st = collections.defaultdict(dict)
    for k, v in a.items():
        p = k.split("|")
        st[p[0], p[1]][p[2]] = float(v[0] in ("right", "both"))
    d = [np.array([x["needed"] - x["both"] for (s_, _), x in st.items() if s_ == w_ and "needed" in x and "both" in x]) for w_ in ("LongMemEval", "BEAM")]
    dr = np.mean([rng.choice(v_, (B, len(v_))).mean(1) for v_ in d], 0)
    one = 100 * float(np.mean([v_.mean() for v_ in d]))
    assert abs(one - 100 * L["b"]) < 0.02, (m, one, L["b"])
    OUT["losses"][f"{m}.development"] |= {"b with interval": {"n": sum(map(len, d)), "value": round(one, 3), "interval": [round(100 * x, 3) for x in q95(dr)]}, "c with interval": {"n": r["by set"]["c"]["n"], "value": 100 * r["by set"]["c"]["value"], "interval": [100 * x for x in r["by set"]["c"]["interval"]]}}
    # the threshold b / (b + c) with its interval: the questions of the three groups are drawn again independently, as for the smallest model (threshold_qwen3-1.7b.json); own random numbers, so no other interval moves
    grown = r["by set"]["c"]["left out, the old value grows with the calendar"]
    dc = np.array([x["both"] - x["outdated"] for (s_, i_), x in st.items() if s_ == "LongMemEval, past" and i_ not in grown])
    assert len(dc) == r["by set"]["c"]["n"] and abs(dc.mean() - L["c"]) < 1e-3
    g3 = np.random.default_rng(20261225 + len(OUT.get("thresholds", {})) + 1)
    b_, c_ = np.mean([g3.choice(v_, (20000, len(v_))).mean(1) for v_ in d], 0), g3.choice(dc, (20000, len(dc))).mean(1)
    zero = np.where(np.maximum(b_, 0) + np.maximum(c_, 0) > 0, np.maximum(b_, 0) / np.maximum(np.maximum(b_, 0) + np.maximum(c_, 0), 1e-12), 0)
    OUT.setdefault("thresholds", {})[m] = {"n of b and c": [sum(map(len, d)), len(dc)], "value": round(100 * L["b"] / (L["b"] + L["c"]), 2), "interval": [round(100 * x, 2) for x in q95(zero)],
                                           "interval, losses below zero kept": [round(100 * x, 2) for x in q95(b_ / (b_ + c_))], "share of draws with b at or below zero": round(float((b_ <= 0).mean()), 3), "share of draws at or above 17/78": round(float((zero >= 17 / 78).mean()), 3)}
    h = json.load(open(f"{RUN}/{mf}_histories/result.json", encoding="utf-8"))["losses on half A"]["twins, dates of the last two facts exchanged"]
    OUT.setdefault("twins", {})[m] = {"n": h["n"], "right on both": round(h["n"] * h["right on both"][0]), "same answer on both": round(h["n"] * h["same answer on both"][0])}
# ---- the loss b on the present questions of each set: lists by labels against all notes, questions whose list the labels change
for (m, s), (T, *_ ) in D.items():
    v = [x for x in T.values() if x["kind"] == "now" and x["effect"]["L1"] == "f"]
    cl = sorted({x["cluster"] for x in v})
    W = rng.multinomial(len(cl), [1 / len(cl)] * len(cl), size=B).astype(float)
    g, at = np.array([x["right"]["L1"] - x["right"]["P"] for x in v]), [cl.index(x["cluster"]) for x in v]
    w = W[:, at]
    OUT["losses"][f"{m}.{s}"]["b on the questions of the set"] = {"n": len(v), "value": round(100 * float(g.mean()), 2), "interval": [round(100 * x, 2) for x in q95((w @ g) / w.sum(1))]}
    if s == "real":
        for k, sign in (("now", 1), ("past", -1)):
            v = [x for x in T.values() if x["kind"] == k]
            cl = sorted({x["cluster"] for x in v})
            w = rng.multinomial(len(cl), [1 / len(cl)] * len(cl), size=B).astype(float)[:, [cl.index(x["cluster"]) for x in v]]
            g = np.array([sign * (x["right"]["A"] - x["right"]["P"]) for x in v])
            OUT["losses"][f"{m}.real"][f"closing, {k}"] = {"n": len(v), "value": round(100 * float(g.mean()), 3), "interval": [round(100 * x, 3) for x in q95((w @ g) / w.sum(1))]}
# ---- answers of the tests
for (m, s) in D:
    p = f"{RUN}/{ {v: k for k, v in V.MOD.items()}[m]}_{ {v: k for k, v in V.SETS.items()}[s]}/tests.json"
    if os.path.exists(p):
        t = json.load(open(p, encoding="utf-8"))
        OUT["tests"][f"{m}.{s}"] = {k: (v if not isinstance(v, (dict, list)) else len(v)) for k, v in t.items()} if isinstance(t, dict) else len(t)
# ---- H2 with intervals, both models together and each alone; H3
WS = {}
for s in SETS:
    cl = sorted({x["cluster"] for x in D["q8b", s][0].values()})
    WS[s] = (cl, np.vstack([np.ones(len(cl)), rng.multinomial(len(cl), [1 / len(cl)] * len(cl), size=B)]).astype(float))
for which, tag in (("other sets", "other"), ("own", "own")):
    cells = []
    for (m, s), (T, used, _, _) in D.items():
        qs, (cl, W), LO = [q for q in T if not (which == "own" and T[q]["cal"])], WS[s], used[which]
        for k in E.KINDS:
            v = [T[q] for q in qs if T[q]["kind"] == k]
            if not v:
                continue
            w = W[:, [cl.index(x["cluster"]) for x in v]]
            den = np.maximum(w.sum(1), 1e-9)
            for d in E.plans(T)[1:]:
                g_, fr, hi_ = ((w @ np.array(x, float)) / den for x in ([x["right"][d] - x["right"]["P"] for x in v], [x["effect"][d] == "f" for x in v], [x["effect"][d] == "h" for x in v]))
                pr = (LO["b"] * fr if k == "now" else 0.0) - {"now": LO["c1"], "past": LO["c"], "other": LO["c0"]}[k] * hi_
                cells.append((m, s, k, 100 * np.abs(g_ - pr), 100 * np.abs(g_)))
    for name, keep in (("all", lambda c: True), ("q8b", lambda c: c[0] == "q8b"), ("phi4", lambda c: c[0] == "phi4"), ("past", lambda c: c[2] == "past"), ("now", lambda c: c[2] == "now")):
        e, z = (np.mean([c[i] for c in cells if keep(c)], 0) for i in (3, 4))
        OUT["h2"][f"{tag}.{name}"] = {"cells": sum(map(keep, cells)), "error": round(float(e[0]), 3), "nothing": round(float(z[0]), 3), "ratio": round(float(e[0] / z[0]), 4), "interval": q95(e[1:] / z[1:])}
    assert abs(OUT["h2"][f"{tag}.all"]["error"] - N[f"m51.h2.{tag}.error"]["value"]) < 0.01 and OUT["h2"][f"{tag}.all"]["cells"] == 72
reg = collections.defaultdict(dict)
for (m, s), (T, used, _, _) in D.items():
    PL, qs, (cl, W) = E.plans(T), [q for q in T if not T[q]["cal"]], WS[s]
    lam, G = sum(T[q]["kind"] == "other" for q in qs) / max(1, sum(T[q]["kind"] != "other" for q in qs)), {}
    for k in E.KINDS:
        v = [T[q] for q in qs if T[q]["kind"] == k]
        w = W[:, [cl.index(x["cluster"]) for x in v]] if v else None
        for d in PL:
            G[d, k] = np.zeros(B + 1) if not v else (w @ np.array([x["right"][d] - x["right"]["P"] for x in v])) / np.maximum(w.sum(1), 1e-9)
    M = np.stack([np.outer(G[d, "now"], 1 - GRID) + np.outer(G[d, "past"], GRID) + lam * G[d, "other"][:, None] for d in PL])
    best = M.max(0)
    for which in ("own", "other sets"):
        pr = {(d, k): (lambda x: x["predicted"] / 100 if x else 0.0)(E.cell(T, qs, d, k, used[which])) for d in PL for k in E.KINDS}
        pick = np.array([(1 - GRID) * pr[d, "now"] + GRID * pr[d, "past"] + lam * pr[d, "other"] for d in PL]).argmax(0)
        reg["chosen, " + which][m, s] = 100 * (best - M[pick, :, np.arange(21)].T).mean(1)
        OUT["h3"][f"designs chosen, {which}, {m}.{s}"] = "".join(PL[i] for i in pick)
    for d in PL:
        reg["always " + d][m, s] = 100 * (best - M[PL.index(d)]).mean(1)
for name, sel in (("both", MODELS), ("q8b", ("q8b",)), ("phi4", ("phi4",))):
    R = {k: np.mean([v[m, s] for m in sel for s in SETS if (m, s) in v], 0) for k, v in reg.items()}
    OUT["h3"][name] = {k: round(float(x[0]), 3) for k, x in R.items() if k not in ("always E", "always F")}
    for w_ in ("own", "other sets"):
        d = R["always P"] - R["chosen, " + w_]
        OUT["h3"][f"{name}: show all minus chosen, {w_}"] = {"value": round(float(d[0]), 3), "interval": q95(d[1:])}
json.dump(OUT, open(f"{SAVE}/large.json", "w", encoding="utf-8"), indent=1)

# ---- tables and the figure
PAIR = {"marks, date rule - closing": ("B|date rule", "A"), "marks, word rule - closing": ("B|word rule", "A"), "marks, model as router - closing": ("B|with the day", "A"), "asked, date rule - closing": ("D|date rule", "A"),
        "asked, model as router - closing": ("D|with the day", "A"), "show all - closing": ("P", "A"), "marks printed - closing": ("G", "A"), "marks printed - show all": ("G", "P"), "marks printed - marks, date rule": ("G", "B|date rule"),
        "marks, date rule - show all": ("B|date rule", "P"), "asked, date rule - marks, date rule": ("D|date rule", "B|date rule")}
known, con, fig = V.known(), [], []
for (m, s), (T, used, _, _) in D.items():
    cal = lambda qs: [q for q in qs if not T[q]["cal"]]     # noqa: E731
    allq, fresh = cal(T), cal(q for q in T if q not in known)
    A, n = V.points(T, allq, list(PAIR.values()))
    F, nf = V.points(T, fresh, list(PAIR.values()))
    for name, ab in PAIR.items():
        con.append({"set": s, "model": m, "difference": name, "value": A[ab]["value"], "lo": A[ab]["lo"], "hi": A[ab]["hi"], "value.fresh": F[ab]["value"], "lo.fresh": F[ab]["lo"], "hi.fresh": F[ab]["hi"], "questions": sum(n.values()), "fresh": sum(nf.values())})
    pr = lambda d: N[f"m51.{s}.{m}.pred.{d}"]["value"]      # noqa: E731
    for design, router, name, p in (("mark and route", "date rule", "marks, date rule - closing", pr("B.daterule")), ("mark and route", "model", "marks, model as router - closing", pr("B.withtheday")),
                                    ("test and route", "date rule", "asked, date rule - closing", pr("D.daterule")), ("test and route", "model", "asked, model as router - closing", pr("D.withtheday")),
                                    ("show all", "", "show all - closing", 0.0), ("show all, marks printed", "", "marks printed - closing", None)):
        x = next(c for c in con if (c["set"], c["model"], c["difference"]) == (s, m, name))
        fig.append({"set": s, "model": m, "design": design, "router": router, "value": x["value"], "lo": x["lo"], "hi": x["hi"], "predicted": "" if p is None else p - pr("A"), "questions": x["questions"]})
for (k, a) in (("mark.daterule.minus.close", "marks, date rule - closing"), ("mark.day.minus.close", "marks, model as router - closing"), ("printed.minus.show", "marks printed - show all"), ("printed.minus.mark.daterule", "marks printed - marks, date rule")):
    for c in con:                                           # the same values as in numbers.json of the evaluation
        if c["difference"] == a:
            y = N[f"m51.{c['set']}.{c['model']}.{k}"]
            assert all(abs(c[i] - y[i]) < 0.02 for i in ("value", "lo", "hi")), (c, y)
write = lambda f, rows: (lambda h: (csv.DictWriter(h, list(rows[0])).writeheader(), csv.DictWriter(h, list(rows[0])).writerows(rows), h.close()))(open(f, "w", encoding="utf-8", newline=""))      # noqa: E731
write(f"{SAVE}/large_contrasts.csv", con)
write(f"{SAVE}/large_eager.csv", fig)
KEEP = [("A", "close at once"), ("B|with the day", "mark and route"), ("B|date rule", "same, date rule"), ("B|word rule", "same, word rule"), ("C", "test when asked"), ("D|with the day", "test and route"), ("D|date rule", "same, date rule"), ("G", "marks printed, nothing hidden"), ("L1", "by labels")]
NAMES = {"real": "Real histories", "validmem": "ValidMem", "memora": "Memora"}
rows = []
src = {(r["set"], r["model"], r["design"]): r for r in csv.DictReader(open(f"{RUN}/rows.csv", encoding="utf-8"))}
long = {"A": "close at once", "B|with the day": "mark and route, with the day", "B|date rule": "mark and route, date rule", "B|word rule": "mark and route, word rule", "C": "test when asked", "D|with the day": "test and route, with the day", "D|date rule": "test and route, date rule", "G": "mark printed, nothing hidden", "L1": "by labels"}
for s in SETS:
    for d, name in KEEP:
        r = {"set": NAMES[s], "design": name, "key": f"{s}|{d}"}
        for mf, m in V.MOD.items():
            x = src[s, mf, long[d]]
            r |= {f"{m}.other": x["predicted, other sets"], f"{m}.own": x["predicted, own"], f"{m}.meas": x["measured"], f"{m}.lo": x["lo"], f"{m}.hi": x["hi"]}
        rows.append(r)
        if s == "real" and d in ("A", "B|word rule"):    # the two designs with the list of kinds run on the real histories only
            e = {"A": "E", "B|word rule": "F"}[d]
            r = {"set": NAMES[s], "design": {"E": "close listed kinds", "F": "mark listed kinds and route"}[e], "key": f"{s}|{e}"}
            for m in MODELS:
                T, used = D[m, s][:2]
                qs = [q for q in T if not T[q]["cal"]]
                x = V.points(T, qs, [(e, "P")])[0][e, "P"]
                pr = lambda w: sum(f * E.cell(T, qs, e, k, used[w])["predicted"] for k, f in (("now", 1 - E.MIX), ("past", E.MIX)))      # noqa: E731
                r |= {f"{m}.other": pr("other sets"), f"{m}.own": pr("own"), f"{m}.meas": x["value"], f"{m}.lo": x["lo"], f"{m}.hi": x["hi"]}
            rows.append(r)
for r in rows:                                              # no zero with a minus sign in print
    r |= {k: ("" if v == "" else 0.0 if abs(float(v)) < 0.05 else v) for k, v in r.items() if k not in ("set", "design", "key")}
write(f"{SAVE}/large_table.csv", rows)
COL = {"P": "right_all", "A": "right_close", "E": "right_close_listed", "B|with the day": "right_mark", "B|date rule": "right_mark_date", "B|word rule": "right_mark_word", "F": "right_mark_listed", "C": "right_asked", "D|with the day": "right_asked_route", "D|date rule": "right_asked_date", "G": "right_printed", "L1": "right_labels"}
write(f"{SAVE}/large_rows.csv", [{"model": m, "set": s, "kind": {"now": "present"}.get(x["kind"], x["kind"]), "question": q, "unit": x["cluster"], "calibration": int(x["cal"]), "read_before": int(q in known), **{c: (int(x["right"][d]) if d in x["right"] else "") for d, c in COL.items()}} for (m, s), (T, *_) in D.items() for q, x in T.items()])
rows = []
for s in SETS:
    for d, name in (("A", "close at once"), ("B|with the day", "mark and route"), ("B|date rule", "same, date rule"), ("C", "test when asked"), ("D|with the day", "test and route"), ("D|date rule", "same, date rule")):
        r = {"set": NAMES[s], "design": name}
        for m in MODELS:
            sh = lambda k, e: (lambda v: "" if not v else round(float(np.mean([x["effect"][d] == e for x in v])), 4))([x for x in D[m, s][0].values() if x["kind"] == k])      # noqa: E731
            r |= {f"{m}.p1": sh("now", "f"), f"{m}.p2": sh("now", "h"), f"{m}.p3": sh("past", "h"), f"{m}.p4": sh("other", "h")}
        rows.append(r)
write(f"{SAVE}/large_rates.csv", rows)
rows = []
for name, comp, rout in (("marks, model as router - closing", "Marks − closing", "model"), ("marks, date rule - closing", "Marks − closing", "date rule"), ("marks, word rule - closing", "Marks − closing", "word rule"),
                         ("marks, date rule - show all", "Marks − show all", "date rule"), ("asked, date rule - marks, date rule", "Asked − marks", "date rule"),
                         ("marks printed - show all", "Printed − show all", "none"), ("marks printed - marks, date rule", "Printed − marks", "date rule"), ("marks printed - closing", "Printed − closing", "none")):
    for tag, w_ in (("", "all"), (".fresh", "new")):
        r = {"compared": comp, "router": rout, "which": w_}
        for s in SETS:
            for m in MODELS:
                c = next(c for c in con if (c["set"], c["model"], c["difference"]) == (s, m, name))
                r |= {f"{s}.{m}": c["value" + tag], f"{s}.{m}.lo": c["lo" + tag], f"{s}.{m}.hi": c["hi" + tag]}
        rows.append(r)
write(f"{SAVE}/large_differences.csv", rows)
print("results/large.json, large_table.csv, large_contrasts.csv, large_differences.csv, large_rates.csv, large_eager.csv")
