"""PUB3 (PLAN_PUB3.md, hashed 2026-12-24T07:29:33Z): does the account of the manuscript foretell what the authors of MemFSM measured on ValidMem with ten answer models?
Source: github.com/zhoushuo119-creator/MemFSM, commit 4bf195721890f1a3d4e31a5631838963586cdb08 (code Apache-2.0, data CC BY 4.0). No model runs here, their files are only read.
Usage: python3 -B published_validmem.py <folder of the release> <out folder> [--halves 10000] [--boot 10000]

Written after step 1 of the plan: names of fields, numbers of records, describing texts, and the classes that their router gave by part were seen, no verdict and no average.
Designs: A no marks; B replaced notes hidden; C notes past their end hidden; D both; E both, with a router. Lists of A to D: validmem_eval_v1_1_per_case.json, of E: validmem_fsm.json
(field retrieved). In every protocol the same notes of other cases are added to the lists of A and D.
Main protocol, chosen before any verdict was opened: results/validmem/path_z ("Hard10, 3-judge majority"): the only one with all ten models, the answers as text and three judges.
Labels: ours (src/reading, loaders.parse_validmem and qtime.sets.validmem_set), not theirs. now: a replaced value stands beside the current one; past: the older
note is needed (asked for the first value, or a passing exception has ended); other: one value, nothing replaced. Beside them, only in the extra tables: nothing (no value holds any more),
lapsed (a passing note that has ended stands beside the value that holds).
Counted questions: the list of A shows the needed note and, for now, an outdated one (nothing, lapsed: the note that no longer holds). freed: D hides every note that misleads and keeps the
needed one; hidden: D hides the needed one; everything else is "unchanged" (THEORY.md, section 2).
Terms of the account: now freed (+b), now hidden (-c1), past hidden (-c), other hidden (-c0). A term with fewer than 10 questions gets no loss; its questions count as unchanged.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

FROZEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reading")
MODELS = {"old": "GPT-4o mini", "gpt4o": "GPT-4o", "gpt5": "GPT-5", "claude": "Claude (Opus)", "sonnet": "Sonnet 4", "gemini": "Gemini 2.5 Pro", "glm5": "GLM-5", "qwen3": "Qwen3-235B",
          "deepseek": "DeepSeek-V3", "qwen25": "Qwen2.5-72B"}                                    # names as in their file cross_llm_hard30f_summary.json
MAIN = "10 more notes, three judges"
PROTOCOLS = {MAIN: "results/validmem/path_z/path_z_{m}.json",
             "no more notes": "results/spot_check/spot_check_validmem_{m}_full_v1_1.json",
             "5 more notes": "results/spot_check/crossllm_hard5_{m}_v1_1.json",
             "10 more notes": "results/spot_check/crossllm_hard_{m}_v1_1.json",
             "30 more notes": "results/validmem/hard30/hard30_{m}.json",
             "5 more notes, keyword rule": "results/validmem/s3_fixed_protocol/s3_{m}.json",
             "yes/no and keyword rule": "results/validmem/v2_constrained/v2_{m}.json",
             "30 more notes, days and end tags only in the list of D": "results/validmem/hard30_fixed/hard30f_{m}.json"}
KINDS = ("now", "past", "other")
TERMS = {("now", "freed"): "b", ("now", "hidden"): "-c1", ("past", "hidden"): "-c", ("other", "hidden"): "-c0"}
MORE = {("past", "freed"): "past, later note hidden", ("nothing", "freed"): "nothing holds, note hidden", ("lapsed", "freed"): "lapsed note beside it hidden", ("lapsed", "hidden"): "lapsed, needed note hidden"}
LEAST = 10


# ---- labels, lists, verdicts
def labels(data):
    """{case: {kind, strict, need, old, question}}. strict: kept by the design step's set (the value can be matched)."""
    if FROZEN not in sys.path:
        sys.path.insert(0, FROZEN)
    import loaders
    from qtime import sets
    b = loaders.parse_validmem(data)
    ts = sets.validmem_set(b)
    own = {q.qid: q for q in ts.Q if q.qid not in ts.made}
    out = {}
    for x in b["questions"]:
        role = lambda r: {i for i, k in x["evidence"] if k == r}                                 # noqa: E731
        late = {*x["later_statements"], *x["lapsed_statements"]}
        if "current" not in {k for _, k in x["evidence"]} or not x["answerable"]:
            kind, old = "nothing", role("superseded") | late
        elif ("asks for the first value" in x["flags"] or "old value holds again" in x["flags"]) and late:
            kind, old = "past", late
        elif role("superseded"):
            kind, old = "now", role("superseded")
        elif late:
            kind, old = "lapsed", late
        else:
            kind, old = "other", set()
        q = own.get(x["qid"])
        if q is not None:
            assert ts.kind[q.qid] == kind, (x["qid"], ts.kind[q.qid], kind)
        out[x["qid"]] = {"kind": kind, "strict": q is not None, "need": role("current"), "old": old, "question": q, "right": ts.right}
    return out


def read(root, path):
    with open(os.path.join(root, path), encoding="utf-8") as f:
        return json.load(f)


def lists_of(root):
    pc = {c["id"]: c for c in read(root, "results/validmem/validmem_eval_v1_1_per_case.json")["per_case"]}
    fsm = {c["id"]: c for c in read(root, "results/validmem/validmem_fsm.json")["per_case"]}
    L = {x: {i: c["configs"][x]["retrieved"] for i, c in pc.items()} for x in "ABCD"}
    L["E"] = {i: fsm[i]["retrieved"] for i in pc if i in fsm}
    few = {x: {i: float(bool(c["configs"][x]["correct"])) for i, c in pc.items()} for x in "ABCD"}
    few["E"] = {i: float(bool(c["E_ok"])) for i, c in pc.items()}
    return L, few, {i: c["q_type"] for i, c in fsm.items()}


def verdicts(root):
    V, answers = {}, {}
    for p, pat in PROTOCOLS.items():
        for m in MODELS:
            if os.path.exists(os.path.join(root, pat.format(m=m))):
                rec = read(root, pat.format(m=m))["per_case"]
                V[p, m] = {c["id"]: (float(c["A_correct"]), float(c["D_correct"])) for c in rec}
                if "A_answer" in rec[0]:
                    answers[p, m] = {c["id"]: (c["A_answer"] or "", c["D_answer"] or "") for c in rec}
    return V, answers


# ---- what a design does to a list
def move(lab, X, Y):
    """counted, state (freed, hidden or unchanged) of one question, from the ids shown by the base X and the design Y"""
    x, y = set(X), set(Y)
    need, old, kind = lab["need"], lab["old"], lab["kind"]
    counted = bool(old & x) if kind == "nothing" else bool(need & x) and (kind not in ("now", "lapsed") or bool(old & x))
    if kind != "nothing" and not need & y:
        return counted, "hidden"
    if old & x and not old & y:
        return counted, "freed"
    return counted, "unchanged"


def table(ids, lab, LX, LY):
    """{kind: counted}, {(kind, state): members} as arrays over ids"""
    mv = {i: move(lab[i], LX[i], LY[i]) for i in ids}
    kinds = sorted({lab[i]["kind"] for i in ids})
    counted = {k: np.array([lab[i]["kind"] == k and mv[i][0] for i in ids]) for k in kinds}
    member = {(k, s): np.array([lab[i]["kind"] == k and mv[i] == (True, s) for i in ids]) for k in kinds for s in ("freed", "hidden", "unchanged")}
    return counted, member


def ci(v, rng, boot):
    v = np.asarray(v, float)
    if not len(v):
        return {"value": None, "n": 0}
    m = v[rng.integers(0, len(v), (boot, len(v)))].mean(1)
    return {"value": round(float(v.mean()), 4), "low": round(float(np.quantile(m, .025)), 4), "high": round(float(np.quantile(m, .975)), 4), "n": len(v)}


def effects(g, member, rng, boot, terms):
    """mean change of the questions of every term: +b, -c1, -c, -c0"""
    return {t: ci(g[member[t]], rng, boot) for t in terms if t in member}


# ---- account by halves
def halves(g, counted, member, terms, n_halves, rng, g_from=None, member_from=None):
    """Losses from one half of the cases (of g_from, member_from, if another design or model gives them), rates and change of the other half.
    {kind: mean error of the account, of "nothing changes", by chance alone if the account were exact}"""
    src_g, src_m = g if g_from is None else g_from, member if member_from is None else member_from
    N = len(g)
    H = (np.argsort(rng.random((n_halves, N)), axis=1) < N // 2).astype(np.float32)
    R, out = 1 - H, {}
    for k in counted:
        use = [t for t in terms if t[0] == k and t in member and src_m[t].sum() >= LEAST]
        c = counted[k]
        if not use or c.sum() < LEAST:
            continue
        nR = R @ c.astype(np.float32)
        real = R @ (c * g).astype(np.float32) / nR
        pred = np.zeros(n_halves, np.float32)
        fake = np.zeros((n_halves, N), np.float32)
        rest = c.copy()
        for t in use:
            s, v = src_m[t], member[t]
            with np.errstate(invalid="ignore", divide="ignore"):
                loss = H @ (s * src_g).astype(np.float32) / (H @ s.astype(np.float32))
            pred += (R @ v.astype(np.float32)) / nR * loss
            if v.any():
                pool = src_g[s]
                fake[:, v] = pool[rng.integers(0, len(pool), (n_halves, int(v.sum())))]
            rest &= ~v
        if rest.any():
            pool = g[rest] - g[rest].mean()
            fake[:, rest] = pool[rng.integers(0, len(pool), (n_halves, int(rest.sum())))]
        lucky = (R * fake).sum(1) / nR
        ok = np.isfinite(pred) & np.isfinite(real)
        part = lambda v: round(100 * float(np.mean(np.abs(v[ok]))), 2)                           # noqa: E731
        out[k] = {"n": int(c.sum()), "predicted": round(100 * float(pred[ok].mean()), 2), "measured": round(100 * float(g[c].mean()), 2), "account": part(real - pred), "nothing changes": part(real),
                  "chance": part(lucky - pred), "other changes": round(100 * float((g * rest).sum() / c.sum()), 2), "halves used": int(ok.sum()), "terms": {f"{a} {b}": int(member[a, b].sum()) for a, b in use}}
    return out


def judge(cells):
    """mean over models and kinds of question; the rule of Q1"""
    if not cells:
        return None
    a, z, c = (float(np.mean([x[k] for x in cells])) for k in ("account", "nothing changes", "chance"))
    return {"cells": len(cells), "account": round(a, 2), "nothing changes": round(z, 2), "chance": round(c, 2), "ratio": round(a / z, 3) if z else None, "holds": a <= z / 2, "too small to test": c > z / 2}


def ratio(v):
    v = [x for x in v if x is not None]
    return None if len(v) < 2 else (round(max(v) / min(v), 2) if min(v) > 0 else "smallest not above 0")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("root"); a.add_argument("out"); a.add_argument("--halves", type=int, default=10000); a.add_argument("--boot", type=int, default=10000)
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(20261224)
    lab = labels(read(a.root, "data/validmem/validmem.json"))
    L, few, route = lists_of(a.root)
    V, answers = verdicts(a.root)
    all_ids = [i for i in lab if i in L["A"]]
    strict = [i for i in all_ids if lab[i]["strict"]]
    O = {"cases": len(all_ids), "kinds, kept by our rule": {k: sum(lab[i]["kind"] == k for i in strict) for k in KINDS}, "kinds, all cases": {k: sum(lab[i]["kind"] == k for i in all_ids) for k in (*KINDS, "nothing", "lapsed")},
         "models": {p: [m for m in MODELS if (p, m) in V] for p in PROTOCOLS}}
    print("cases", O["cases"], "| kept by our rule", O["kinds, kept by our rule"], "| all", O["kinds, all cases"])
    diff = lambda p, m, ids: np.array([V[p, m][i][1] - V[p, m][i][0] for i in ids])              # noqa: E731

    # rates
    counted, member = table(strict, lab, L["A"], L["D"])
    O["rates of D"] = {k: {"counted": int(counted[k].sum()), **{s: int(member[k, s].sum()) for s in ("freed", "hidden", "unchanged")}} for k in KINDS}
    print("what D does to the lists:", O["rates of D"])

    # (i) losses per model, main protocol
    here = [m for m in MODELS if (MAIN, m) in V]
    G = {m: diff(MAIN, m, strict) for m in here}
    O["losses"] = {m: {TERMS[t]: v for t, v in effects(G[m], member, rng, a.boot, TERMS).items()} for m in here}
    base = {m: {k: round(float(np.mean([V[MAIN, m][i][0] for i, c in zip(strict, counted[k]) if c])), 3) for k in KINDS if counted[k].any()} for m in here}
    O["right without marks"] = base
    print("\n(i) change of the questions of each term (mean, interval, n), main protocol")
    show = lambda v: "      -            " if v["value"] is None else "%+.2f [%+.2f, %+.2f] %3d" % (v["value"], v["low"], v["high"], v["n"])  # noqa: E731
    for m in here:
        print("  %-15s" % MODELS[m], " | ".join(f"{k} {show(v)}" for k, v in O["losses"][m].items()), "| right without marks", base[m])
    val = lambda m, k: O["losses"][m][k]["value"] if O["losses"][m].get(k, {"n": 0})["n"] >= LEAST else None                                   # noqa: E731
    O["Q2"] = {"b, largest over smallest": ratio([val(m, "b") for m in here]), "c, largest over smallest": ratio([None if val(m, "-c") is None else -val(m, "-c") for m in here])}
    r = O["Q2"]
    big = lambda x: x == "smallest not above 0" or (x is not None and x > 2)                     # noqa: E731
    r["holds"] = None if None in (r["b, largest over smallest"], r["c, largest over smallest"]) else bool(big(r["b, largest over smallest"]) and not big(r["c, largest over smallest"]))
    print("Q2:", r)

    # (ii) account by halves
    O["account"] = {m: halves(G[m], counted, member, TERMS, a.halves, rng) for m in here}
    O["Q1"] = judge([x for m in here for x in O["account"][m].values()])
    print("\n(ii) D against A: losses from one half of the cases, rates and change from the other")
    for m in here:
        for k, x in O["account"][m].items():
            print("  %-15s %-6s n %3d predicted %+6.1f measured %+6.1f | error %5.2f, nothing changes %5.2f, chance %5.2f | other changes %+5.1f" % (MODELS[m], k, x["n"], x["predicted"], x["measured"], x["account"], x["nothing changes"], x["chance"], x["other changes"]))
    print("Q1:", O["Q1"])

    # (iii) across models, rates of all cases (the lists are the same for every model)
    def carried(src, m, k):
        """predicted change of kind k for model m with the losses of the models src"""
        c = counted[k].sum()
        return 100 * float(sum(member[t].sum() / c * np.mean([G[s][member[t]].mean() for s in src]) for t in TERMS if t[0] == k and member[t].sum() >= LEAST)), 100 * float(G[m][counted[k]].mean())
    able = [k for k in KINDS if any(member[t].sum() >= LEAST for t in TERMS if t[0] == k)]
    ways = {"losses of GPT-4o mini for the others": [(["old"], m) for m in here if m != "old"], "losses of the others for GPT-4o mini": [([s for s in here if s != "old"], "old")], "losses of the nine others for each (added)": [([s for s in here if s != m], m) for m in here]}
    O["across models"] = {}
    print("\n(iii) losses carried from model to model")
    for w, pairs in ways.items():
        cells = [(m, k, *carried(src, m, k)) for src, m in pairs if src and all(s in here for s in (*src, m)) for k in able]
        if not cells:
            continue
        err, zero = float(np.mean([abs(p - r) for *_, p, r in cells])), float(np.mean([abs(r) for *_, r in cells]))
        O["across models"][w] = {"cells": [{"model": MODELS[m], "asked": k, "predicted": round(p, 1), "measured": round(r, 1)} for m, k, p, r in cells], "error": round(err, 2), "nothing changes": round(zero, 2), "ratio": round(err / zero, 3) if zero else None}
        print("  %-45s error %5.2f, nothing changes %5.2f, ratio %s" % (w, err, zero, O["across models"][w]["ratio"]))

    # (iv) the router at five mixes: their file, one model (GPT-4o mini), part C
    mix = read(a.root, "results/validmem/mixed_workload_figure.json")
    if "old" in here:
        e = {t: float(G["old"][member[t]].mean()) for t in TERMS if member[t].sum() >= LEAST}
        C = mix["configs_per_case"]
        groups = {g: [i for i, v in C["E"].items() if v["intent"] == g and i in lab] for g in ("current", "historical")}
        state = lambda i, X: e.get((lab[i]["kind"], s[1]), 0.0) if (s := move(lab[i], L["A"][i], L[X][i]))[0] else 0.0                          # noqa: E731
        pred = {g: np.array([state(i, "E") - state(i, "D") for i in ids]) for g, ids in groups.items()}
        real = {g: np.array([float(C["E"][i]["correct"]) - float(C["D"][i]["correct"]) for i in ids]) for g, ids in groups.items()}
        past = {i for g in groups.values() for i in g if route.get(i) != "CURRENT_STATE"}
        O["router"] = {"present read as past": [len(past & set(groups["current"])), len(groups["current"])], "past read as present": [len(set(groups["historical"]) - past), len(groups["historical"])]}
        O["mix"], signs = {}, []
        print("\n(iv) router errors", O["router"])
        for key in mix["ratios"]:
            cu, hi = (int(x) for x in key.split(":"))
            w = np.array([int(len(groups["current"]) * cu / 100), int(len(groups["historical"]) * hi / 100)], float)
            f = lambda v: float(100 * (w[0] * (v["current"].mean() if w[0] else 0) + w[1] * (v["historical"].mean() if w[1] else 0)) / w.sum())  # noqa: E731
            boot = [f({g: v[rng.integers(0, len(v), len(v))] for g, v in real.items()}) for _ in range(min(a.boot, 4000))]
            x = {"share of past questions": round(float(w[1] / w.sum()), 3), "predicted": round(f(pred), 1), "measured": round(f(real), 1), "interval": [round(float(q), 1) for q in np.quantile(boot, (.025, .975))], "printed by them (one draw)": round(mix["ratios"][key]["E"] - mix["ratios"][key]["D"], 1)}
            O["mix"][key] = x
            if abs(x["predicted"]) > 2:
                signs.append(x["predicted"] * x["measured"] > 0)
            print("  %-7s" % key, x)
        O["Q3"] = {"ratios with a predicted gain above 2 points": len(signs), "sign right": sum(signs), "holds": all(signs) if signs else "nothing above 2 points"}
        print("Q3:", O["Q3"])

    # ---- extra tables, written before the look, none of them decides Q1 to Q3
    rows, X = [], {}
    wide_c, wide_m = table(all_ids, lab, L["A"], L["D"])
    print("\nEXTRA 1: losses in every protocol (kept cases); 2: with our value match")
    for (p, m) in V:
        for t, v in effects(diff(p, m, strict), member, rng, a.boot, TERMS).items():
            rows.append({"protocol": p, "model": MODELS[m], "cases": "kept by our rule", "scored by": "theirs", "term": TERMS[t], **v})
        for t, v in effects(diff(p, m, all_ids), wide_m, rng, a.boot, {**TERMS, **MORE}).items():
            rows.append({"protocol": p, "model": MODELS[m], "cases": "all", "scored by": "theirs", "term": {**TERMS, **MORE}[t], **v})
    match = lambda i, ans: float(lab[i]["right"](lab[i]["question"], ans))                       # noqa: E731
    agree = {}
    for (p, m), ans in answers.items():
        ours = np.array([[match(i, x) for x in ans[i]] for i in strict]); theirs = np.array([V[p, m][i] for i in strict])
        agree[f"{p} | {MODELS[m]}"] = round(float((ours == theirs).mean()), 3)
        for t, v in effects(ours[:, 1] - ours[:, 0], member, rng, a.boot, TERMS).items():
            rows.append({"protocol": p, "model": MODELS[m], "cases": "kept by our rule", "scored by": "our value match", "term": TERMS[t], **v})
        if p == MAIN:
            X.setdefault("account with our value match", {})[m] = halves(ours[:, 1] - ours[:, 0], counted, member, TERMS, a.halves // 5, rng)
    X["agreement of their verdict with our value match"] = agree
    X["Q1 with our value match"] = judge([x for v in X.get("account with our value match", {}).values() for x in v.values()])
    print("  agreement", agree, "\n  Q1 with our value match", X["Q1 with our value match"])
    for p in PROTOCOLS:
        z = [halves(diff(p, m, strict), counted, member, TERMS, a.halves // 5, rng) for m in MODELS if (p, m) in V]
        X.setdefault("Q1 in every protocol", {})[p] = judge([x for v in z for x in v.values()])
        bs = [r["value"] for r in rows if r["protocol"] == p and r["term"] == "b" and r["cases"] == "kept by our rule" and r["scored by"] == "theirs"]
        cs = [-r["value"] for r in rows if r["protocol"] == p and r["term"] == "-c" and r["cases"] == "kept by our rule" and r["scored by"] == "theirs" and r["value"] is not None]
        print("  %-56s %2d models, b %s to %s, c %s to %s | Q1 %s" % (p, len(z), min(bs, default=None), max(bs, default=None), min(cs, default=None), max(cs, default=None), X["Q1 in every protocol"][p]))
    five = {**TERMS, **MORE}
    X["account with five kinds"] = {m: halves(diff(MAIN, m, all_ids), wide_c, wide_m, five, a.halves // 5, rng) for m in here}
    X["Q1 with five kinds and the later note"] = judge([x for v in X["account with five kinds"].values() for x in v.values()])
    print("EXTRA 3: all cases, five kinds, the later note of past questions as a term of its own:", X["Q1 with five kinds and the later note"])
    print("EXTRA 4: GPT-4o mini, no more notes, their judge: losses from D on one half, rates of another design on the other half")
    n_few = {x: np.array([few[x][i] for i in strict]) for x in few}
    for y in "BCE":
        ids_ok = np.array([i in L[y] for i in strict])
        cy, my = table([i if i in L[y] else None for i in strict] if not ids_ok.all() else strict, lab, L["A"], L[y])
        X[f"design {y} from the losses of D"] = z = halves(n_few[y] - n_few["A"], cy, my, TERMS, a.halves // 5, rng, n_few["D"] - n_few["A"], member)
        for k, x in z.items():
            print("  %s %-6s n %3d predicted %+6.1f measured %+6.1f | error %5.2f, nothing changes %5.2f, chance %5.2f" % (y, k, x["n"], x["predicted"], x["measured"], x["account"], x["nothing changes"], x["chance"]), {s: int(my[k, s].sum()) for s in ("freed", "hidden")})
    his = read(a.root, "results/validmem/historical_recall_partA.json")["per_case"]
    ga = np.array([float(c["A_correct"]) - float(c["D_correct"]) for c in his])
    gone = np.array([c["id"] in lab and bool(lab[c["id"]]["old"] & set(L["A"][c["id"]])) and not lab[c["id"]]["old"] & set(L["D"][c["id"]]) for c in his])
    X["asked for the replaced value (their 50 questions, GPT-4o mini)"] = {"c, all": ci(ga, rng, a.boot), "c, older note hidden by D": ci(ga[gone], rng, a.boot), "router against D": ci(np.array([float(c["E_correct"]) - float(c["D_correct"]) for c in his]), rng, a.boot)}
    print("EXTRA 5:", X["asked for the replaced value (their 50 questions, GPT-4o mini)"])
    O["extra"] = X
    with open(os.path.join(a.out, "losses_validmem.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["protocol", "model", "cases", "scored by", "term", "value", "low", "high", "n"]); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "dots_validmem.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "asked", "n", "predicted", "measured", "error of the account", "error of nothing changes", "error by chance"])
        w.writerows([MODELS[m], k, x["n"], x["predicted"], x["measured"], x["account"], x["nothing changes"], x["chance"]] for m in here for k, x in O["account"][m].items())
    json.dump(O, open(os.path.join(a.out, "published_validmem.json"), "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print("\nwritten to", a.out)


if __name__ == "__main__":
    main()
