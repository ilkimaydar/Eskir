"""Evaluation of MEM-51_gpu_main by the rules of PLAN_SEALED_AMENDMENT_3.md (df8c085664afac43), written before its result. One command, no model:
  python3 -B eval_51.py <results/reading/MEM-51, or the folder out of a new run> <new folder for the report>
Writes report.json, rows.csv (one line per set, model and design, in the form of Table 3), numbers.json (keys m51.<set>.<model>. ... for the writer) and prints a summary with the decisions D1 and D2.
Every comparison stands twice: on all drawn questions that were read (this decides) and, with .fresh in the key, on those that no model of ours had read before (MEM-S1, S2, S3a, S3b, S4).
Functions of eval_cpu.py: load, cell, plans, MIX. Intervals: 2,000 resamples of subjects, cases or persons, calibration questions left out, as in Table 3; signs with 4,000. A run that was cut gives whole questions; what is missing is named."""
import collections, csv, datetime, glob, gzip, hashlib, json, os, sys, tarfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import eval_cpu as E                                                       # noqa: E402
from eval_r1 import wilson                                                 # noqa: E402

MOD, SETS = {"qwen3-8b": "q8b", "phi-4": "phi4"}, {"histories": "real", "validmem": "validmem", "memora": "memora"}
R_ = {"with the day": "day", "without the day": "noday", "date rule": "daterule", "word rule": "wordrule", "told": "told"}
NAME = {"q8b": "Qwen3-8B", "phi4": "Phi-4", "real": "the real histories", "validmem": "ValidMem", "memora": "Memora"}
DES = {"A": "close at once", **{"B|" + r: f"mark and route, {r}" for r in R_}, "C": "test when asked", **{"D|" + r: f"test and route, {r}" for r in R_}, "G": "mark printed, nothing hidden", "L1": "by labels"}
SEED = 20261224


def known():
    """questions that small models of ours had read"""
    K = set()
    for f in ("S1", "S4", "S2", "S3a", "S3b"): K |= set(E.load(os.path.join(HERE, "..", "..", "results", "reading", "MEM-" + f))[2])
    return K


def load(folder):
    _, model, T, used, _ = E.load(folder); R = json.load(open(folder + "/result.json", encoding="utf-8")); Q = json.load(open(folder + "/routers.json", encoding="utf-8")); p = folder + "/printed.json"; G = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    for q, x in T.items():
        r = Q[q]; now = {"with the day": r["with the day"] > 0, "without the day": r["without the day"] > 0, "date rule": not r["date rule"], "word rule": not r["word rule"], "told": x["kind"] != "past"}; x["now"] = now
        for f in ("right", "effect", "list"):
            for n, v in now.items(): x[f]["B|" + n] = x[f]["A" if v else "P"]; x[f]["D|" + n] = x[f]["C" if v else "P"]
        if q in G: x["right"]["G"], x["effect"]["G"], x["marks"] = G[q]["right"], "s", len(G[q]["marks"])
        assert x["right"]["B"] == x["right"]["B|with the day"] and x["right"]["D"] == x["right"]["D|with the day"], q                  # the job's own designs B and D use the prompt with the day
    if os.path.exists(folder + "/rows.tsv"): drawn = min(300, len(json.load(gzip.open(folder + "/items.json.gz", "rt", encoding="utf-8") if os.path.exists(folder + "/items.json.gz") else open(folder + "/items.json", encoding="utf-8"))) - len({r["id"] for r in csv.DictReader(open(folder + "/rows.tsv", encoding="utf-8"), delimiter="\t") if r["half"] == "A"}))
    else: drawn = R["tests"]["questions drawn that count"]
    return T, used, R, Q, drawn


def points(T, qs, pairs, draws=2000):
    """gain of design a over design b in points per question about a changed pair at 17/78 past questions; all pairs with the same resamples"""
    qs = [q for q in qs if all(d in T[q]["right"] for ab in pairs for d in ab)]; n = collections.Counter(T[q]["kind"] for q in qs)
    if not n["now"] or not n["past"]: return {ab: None for ab in pairs}, dict(n)
    cl = sorted({T[q]["cluster"] for q in qs}); at = {c: i for i, c in enumerate(cl)}; W = np.random.default_rng(SEED).multinomial(len(cl), [1 / len(cl)] * len(cl), size=draws).astype(float); lam = n["other"] / (n["now"] + n["past"]); w = {"now": 1 - E.MIX, "past": E.MIX, "other": lam}
    I = {k: [q for q in qs if T[q]["kind"] == k] for k in w}; C = {k: np.array([at[T[q]["cluster"]] for q in v], int) for k, v in I.items()}; N = {k: np.bincount(C[k], minlength=len(cl)).astype(float) for k in w}; out = {}
    for a, b in pairs:
        one, dr = 0.0, np.zeros(draws)
        for k, f in w.items():
            if not I[k]: continue
            d = np.array([T[q]["right"][a] - T[q]["right"][b] for q in I[k]]); S = np.bincount(C[k], weights=d, minlength=len(cl)); m = W @ N[k]; one += f * d.mean(); dr += f * np.divide(W @ S, m, out=np.zeros(draws), where=m > 0)
        out[a, b] = dict(zip(("value", "lo", "hi"), (100 * float(one), *(100 * float(x) for x in np.quantile(dr, [.025, .975])))))
    return out, dict(n)


def sign(T, Q, qs, prompt, persons, draws=4000):
    """percent of the pairs in which a present question scores higher than a past one"""
    P, O = ([q for q in qs if T[q]["kind"] == k] for k in ("now", "past")); a, b = (np.array([Q[q][prompt] for q in v]) for v in (P, O)); rng = np.random.default_rng(SEED)
    if not len(a) or not len(b): return None
    M = (a[:, None] > b[None]) + .5 * (a[:, None] == b[None])
    if persons:
        cl = sorted({T[q]["cluster"] for q in qs}); W = rng.multinomial(len(cl), [1 / len(cl)] * len(cl), size=draws).astype(float); wp, wo = (W[:, [cl.index(T[q]["cluster"]) for q in v]] for v in (P, O))
    else: wp, wo = (rng.multinomial(len(v), [1 / len(v)] * len(v), size=draws).astype(float) for v in (P, O))
    s = wp.sum(1) * wo.sum(1); d = ((wp @ M) * wo).sum(1)[s > 0] / s[s > 0]
    return {"value": 100 * float(M.mean()), "lo": 100 * float(np.quantile(d, .025)), "hi": 100 * float(np.quantile(d, .975))}


def verdict(x): return "missing" if x is None else "above" if x["lo"] > 0 else "below" if x["hi"] < 0 else "open"


def main():
    src = os.path.abspath(sys.argv[1]); stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ"); dest = sys.argv[2]; os.makedirs(dest); out = src
    if os.path.exists(src + "/out.bin"):
        with tarfile.open(src + "/out.bin") as t: t.extractall(dest, filter="data")
        out = dest + "/out"
    KN, REP, N, ROWS = known(), {"runs": {}, "missing": []}, {}, []
    def put(k, v, unit, how=""):
        if v is not None: N["m51." + k] = {**(v if isinstance(v, dict) else {"value": v}), "unit": unit, **({"how": how} if how else {})}
    for m, mm in MOD.items():
        for step, s in SETS.items():
            f = f"{out}/{m}_{step}"; a = f"{s}.{mm}"
            if not all(os.path.exists(f"{f}/{x}") for x in ("result.json", "routers.json")): REP["missing"].append(a); continue
            T, used, R, Q, drawn = load(f)
            if not T: REP["missing"].append(a); continue
            X = {"questions read": dict(collections.Counter(x["kind"] for x in T.values())), "drawn that count": drawn, "enough": len(T) >= 2 / 3 * drawn, "seconds": R["lm"]["seconds"], "answers at the token limit": len(R["lm"]["answers at the token limit"]), "blocks not read": R["lm"].get("blocks not read, time was up", 0), "settings": R["lm"]["settings"]}; REP["runs"][a] = X
            put(a + ".read", len(T), "questions"); put(a + ".drawn", drawn, "questions")
            pairs = [("A", "P"), ("C", "P"), ("L1", "P"), *((d + r, b) for r in R_ for d, b in (("B|", "A"), ("B|", "P"), ("D|", "C"), ("D|", "P"), ("D|", "B|" + r)))]; gp = [("G", "P"), ("G", "A"), ("G", "B|date rule"), ("G", "B|with the day")]
            for part, sel in (("", lambda q: True), (".fresh", lambda q: q not in KN)):
                qs = [q for q in T if not T[q]["cal"] and sel(q)]; g, n = points(T, qs, pairs); h, n2 = points(T, [q for q in qs if "G" in T[q]["right"]], gp); X["points" + part] = {f"{x} - {y}": v for (x, y), v in {**g, **h}.items()}; X["behind the points" + part], X["behind the printed mark" + part] = n, n2
                for (x, y), v in {**g, **h}.items():
                    kx = {"A": "close", "C": "ask", "L1": "labels", "G": "printed"}.get(x) or {"B": "mark", "D": "askroute"}[x[0]] + "." + R_[x[2:]]; ky = {"P": "show", "A": "close", "C": "ask"}.get(y) or "mark." + R_[y[2:]]; put(f"{a}.{kx}.minus.{ky}{part}", v, "points", f"{DES.get(x, x)} minus {'showing all notes' if y == 'P' else DES.get(y, y)}, 17/78 past questions" + (", questions that no model of ours had read before" if part else ""))
                al = [q for q in T if sel(q)]; X["router" + part] = {}
                for r, kr in R_.items():
                    if r == "told": continue
                    e = {k: [sum(T[q]["now"][r] == (k == "past") for q in al if T[q]["kind"] == k), sum(T[q]["kind"] == k for q in al)] for k in ("now", "past", "other")}; z = {"errors": e, "wilson": {k: wilson(*v) for k, v in e.items() if v[1]}}
                    if r.endswith("day"): z["sign"] = sign(T, Q, al, r, s == "memora"); put(f"{a}.sign.{kr}{part}", z["sign"], "percent", "pairs in which a present question scores higher than a past one; 50 is chance")
                    X["router" + part][r] = z
                    for k, v in e.items():
                        if v[1]: put(f"{a}.wrong.{k}.{kr}{part}", {"value": v[0], "n": v[1]}, "questions"); put(f"{a}.wrongshare.{k}.{kr}{part}", {"value": 100 * v[0] / v[1], "lo": z["wilson"][k][0], "hi": z["wilson"][k][1]}, "percent", "Wilson interval")
            qs = [q for q in T if not T[q]["cal"]]; n = collections.Counter(T[q]["kind"] for q in qs); lam = n["other"] / max(1, n["now"] + n["past"]); X["right with all notes, percent"] = {k: 100 * E.P_right([T[q] for q in qs if T[q]["kind"] == k]) for k in E.KINDS if n[k]}
            for k, v in X["right with all notes, percent"].items(): put(f"{a}.all.{k}", v, "percent")
            X["losses"] = {w: {k: v for k, v in used[w].items() if k in ("b", "c1", "c", "c0")} for w in used}
            for w in used:
                for k, v in X["losses"][w].items(): put(f"{a}.loss.{k}.{'own' if w == 'own' else 'other'}", 100 * v, "points")
            er = {}
            for w in ("other sets", "own"):                                 # H2: mean absolute error over designs and kinds of question
                v = [E.cell(T, [q for q in T if not (w == "own" and T[q]["cal"])], d, k, used[w]) for d in E.plans(T)[1:] for k in E.KINDS]; v = [x for x in v if x]; er[w] = {"error": float(np.mean([abs(x["error"]) for x in v])), "nothing changes": float(np.mean([abs(x["measured"]) for x in v])), "cells": len(v), "sum": [sum(abs(x["error"]) for x in v), sum(abs(x["measured"]) for x in v)]}
                put(f"{a}.h2.{'own' if w == 'own' else 'other'}.error", er[w]["error"], "points"); put(f"{a}.h2.{'own' if w == 'own' else 'other'}.nothing", er[w]["nothing changes"], "points")
            X["H2"] = er
            ROWS.append({"set": s, "model": m, "design": "all notes, percent right on present / past", "measured": " / ".join(f"{X['right with all notes, percent'].get(k, float('nan')):.0f}" for k in ("now", "past")), "questions": sum(n.values())})
            for d, name in DES.items():
                v = X["points"].get(f"{d} - P")
                if v is None: continue
                pr = {}
                for w in ("other sets", "own"):
                    c = {k: E.cell(T, qs, d, k, used[w]) for k in E.KINDS} if d != "G" else {}; pr[w] = sum(f * c[k]["predicted"] for k, f in (("now", 1 - E.MIX), ("past", E.MIX), ("other", lam)) if c.get(k)) if c else None
                if pr["other sets"] is not None: put(f"{a}.{'pred.' + d.replace('|', '.').replace(' ', '')}", pr["other sets"], "points", f"{name}, predicted with the losses of other sets")
                ROWS.append({"set": s, "model": m, "design": name, "predicted, other sets": pr["other sets"], "predicted, own": pr["own"], "measured": v["value"], "lo": v["lo"], "hi": v["hi"], "questions": sum(n.values()) if d != "G" else sum(X["behind the printed mark"].values())})
    runs = REP["runs"]; D = {}
    for name, r in (("D1, the model as router, prompt with the day", "with the day"), ("D2, date rule as router", "date rule")):
        for part in ("", ".fresh"):
            ok = lambda a: a in runs and runs[a]["enough"]; get = lambda a: runs[a]["points" + part][f"B|{r} - A"]      # noqa: E731
            each = {s: {mm: verdict(get(f"{s}.{mm}")) if ok(f"{s}.{mm}") else "missing" for mm in MOD.values()} for s in SETS.values()}; good = [s for s, v in each.items() if set(v.values()) == {"above"}]; gone = [s for s, v in each.items() if "missing" in v.values()]
            D[name + (", fresh questions" if part else "")] = {"by set and model": each, "sets that count": good, "verdict": "holds" if len(good) >= 2 else "not decided" if len(good) + len(gone) >= 2 else "does not hold"}
    REP["decisions"] = D; dia = [f"{s}.{m}" for s in ("validmem", "memora") for m in MOD.values()]; best = {a: [d for d in ("A - P", "C - P", *(f"{x}|{r} - P" for x in "BD" for r in R_ if r != "told")) if a in runs and verdict(runs[a]["points"][d]) == "above"] for a in dia}
    REP["showing all notes stays the best fixed design on the dialogues"] = "not decided" if any(a not in runs for a in dia) else not any(best.values()); REP["designs above showing all notes on the dialogues"] = best
    REP["printed mark"] = {a: {k: [verdict(x["points"][k]), x["points"][k]] for k in ("G - P", "G - A", "G - B|date rule")} for a, x in runs.items()}
    tot = {w: [sum(x["H2"][w]["sum"][i] for x in runs.values()) for i in (0, 1)] + [sum(x["H2"][w]["cells"] for x in runs.values())] for w in ("other sets", "own")}; REP["H2 over all runs"] = {w: {"error": v[0] / max(1, v[2]), "nothing changes": v[1] / max(1, v[2]), "ratio": v[0] / max(1e-9, v[1]), "at most one half": v[0] <= v[1] / 2, "cells": v[2]} for w, v in tot.items()}
    for w, v in REP["H2 over all runs"].items(): put(f"h2.{'own' if w == 'own' else 'other'}.error", v["error"], "points"); put(f"h2.{'own' if w == 'own' else 'other'}.nothing", v["nothing changes"], "points"); put(f"h2.{'own' if w == 'own' else 'other'}.ratio", v["ratio"], "ratio")
    REP["said in any case"] = "Both sets had been opened by small models, and the prompt of the router and the rules were chosen after their answers were known."; REP["program sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]
    clean = lambda v: bool(v) if isinstance(v, np.bool_) else float(v)      # noqa: E731
    json.dump(REP, open(dest + "/report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=clean); json.dump({"decisions": D, "said in any case": REP["said in any case"], "numbers": dict(sorted(N.items()))}, open(dest + "/numbers.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    with open(dest + "/rows.csv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, ["set", "model", "design", "predicted, other sets", "predicted, own", "measured", "lo", "hi", "questions"]); w.writeheader(); w.writerows(ROWS)
    p = lambda v: "missing" if v is None else f"{v['value']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]"      # noqa: E731
    for a, x in runs.items():
        print(f"== {a}: read {sum(x['questions read'].values())} of {x['drawn that count']} {x['questions read']} | right with all notes {({k: round(v) for k, v in x['right with all notes, percent'].items()})} | H2 {x['H2']['other sets']['error']:.1f} against {x['H2']['other sets']['nothing changes']:.1f}")
        for r in ("with the day", "without the day", "date rule", "word rule"): z = x["router"][r]; print(f"   router, {r:16s} wrong {z['errors']}" + (f" | sign {p(z['sign'])}" if "sign" in z else "") + f" | marks minus closing {p(x['points'][f'B|{r} - A'])}, minus all notes {p(x['points'][f'B|{r} - P'])} | fresh, minus closing {p(x['points.fresh'][f'B|{r} - A'])}")
        print(f"   closing minus all notes {p(x['points']['A - P'])} | told minus closing {p(x['points']['B|told - A'])} | printed mark minus all notes {p(x['points']['G - P'])}, minus closing {p(x['points']['G - A'])}, minus marks with the date rule {p(x['points']['G - B|date rule'])} | test when asked, date rule: D - B {p(x['points']['D|date rule - B|date rule'])}")
    print("missing:", REP["missing"] or "nothing"); print("H2 over all runs", {w: {k: round(float(z), 2) if isinstance(z, (float, np.floating)) else bool(z) if isinstance(z, np.bool_) else z for k, z in v.items()} for w, v in REP["H2 over all runs"].items()})
    for k, v in D.items(): print(k, "->", v["verdict"].upper(), v["by set and model"])
    print("showing all notes stays the best fixed design on the dialogues:", REP["showing all notes stays the best fixed design on the dialogues"]); print("report, rows.csv, numbers.json in", dest)


if __name__ == "__main__":
    main()
