"""Evaluation of MEM-R1 (the router with the day of asking), written before its result is back, by the rules of PLAN_MEM_R1.md.
Runs no model: scores from the job, answers from MEM-S1, S2, S3a, S3b and S4 as stored.
1 sign: share of the pairs of a present and a past question in which the present one scores higher; 10,000 draws of questions inside each kind, of persons on Memora
2 errors at the fixed cut 0, Wilson intervals; "tells them apart" if the upper ends lie below 20 and 50 percent, "does not" if the lower end for past questions lies above 50, else not decided
3 marks with this router minus closing at once and minus showing all notes, 17/78 past questions, weights and 2,000 resamples as in Table 3 (functions of eval_cpu.py); beside it the same for the old prompt, the date rule, the word rule and
  a router without errors ("told")
Usage: python3 -B eval_r1.py <result.json of the job> <new report.json> <new numbers.json>"""
import collections
import datetime
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import eval_cpu as E                                                       # noqa: E402
from router_rules import date_rule, word_rule                              # noqa: E402

RUNS, SEED = os.path.join(HERE, "..", "..", "results", "reading"), 20261224
GROUPS = {("real", "q17"): ["S1"], ("real", "q4b"): ["S4"], ("validmem", "q17"): ["S2"], ("memora", "q17"): ["S3a", "S3b"]}


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5
    return [100 * max(0.0, (c - h) / d), 100 * min(1.0, (c + h) / d)]


def share(a, b):
    """percent of the pairs (a, b) with a above b, ties half"""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]
    return 100 * float((a > b).mean() + .5 * (a == b).mean())


def signs(rows, unit, draws=10000):
    """share before, after, difference with intervals; the same resample for both prompts"""
    rng = np.random.default_rng(SEED); P, O = ([r for r in rows if r["kind"] == k] for k in ("present", "past")); col = lambda v, p: np.array([r[p] for r in v])      # noqa: E731
    A = {p: (col(P, p)[:, None] > col(O, p)[None]) + .5 * (col(P, p)[:, None] == col(O, p)[None]) for p in ("before", "after")}; out = []
    cl = sorted({r["cluster"] for r in rows}); ip, io = ([cl.index(r["cluster"]) for r in v] for v in (P, O))
    for _ in range(draws):
        if unit:
            w = np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl)).astype(float); wp, wo = w[ip], w[io]
            if not wp.sum() or not wo.sum(): continue
        else:
            wp, wo = np.bincount(rng.integers(0, len(P), len(P)), minlength=len(P)).astype(float), np.bincount(rng.integers(0, len(O), len(O)), minlength=len(O)).astype(float)
        x = [100 * float(wp @ A[p] @ wo) / (wp.sum() * wo.sum()) for p in ("before", "after")]; out.append([*x, x[1] - x[0]])
    q = np.quantile(np.array(out), [.025, .975], axis=0); one = [100 * float(A[p].mean()) for p in ("before", "after")]; one.append(one[1] - one[0])
    return {n: {"value": one[i], "lo": float(q[0][i]), "hi": float(q[1][i])} for i, n in enumerate(("before", "after", "difference"))}


def marks(T, reads):
    """gain of mark and route with several routers over closing at once and over showing all; reads: router -> question -> read as present"""
    for r, now in reads.items():
        for q, x in T.items():
            for f in ("right", "effect", "list"): x[f]["R:" + r] = x[f]["A" if now[q] else "P"]; x[f]["Q:" + r] = x[f]["C" if now[q] else "P"]
    qs = [q for q in T if not T[q]["cal"]]; n = collections.Counter(T[q]["kind"] for q in qs); lam = n["other"] / (n["now"] + n["past"]); cl = sorted({T[q]["cluster"] for q in qs}); ds = ["A", "C", *(a + r for r in reads for a in ("R:", "Q:"))]
    mix = lambda G, d: 100 * ((1 - E.MIX) * G[d, "now"] + E.MIX * G[d, "past"] + lam * G[d, "other"]); rng = np.random.default_rng(SEED)      # noqa: E731
    one = E.gains(T, qs, collections.defaultdict(lambda: 1.0), ds); B = [E.gains(T, qs, dict(zip(cl, rng.multinomial(len(cl), [1 / len(cl)] * len(cl)))), ds) for _ in range(2000)]
    iv = lambda f: dict(zip(("value", "lo", "hi"), (f(one), *map(float, np.quantile([f(g) for g in B], [.025, .975])))))      # noqa: E731
    return {"questions": dict(n), "close": {"show": iv(lambda g: mix(g, "A"))}, **{r: {"close": iv(lambda g: mix(g, "R:" + r) - mix(g, "A")), "show": iv(lambda g: mix(g, "R:" + r)), "test when asked": iv(lambda g: mix(g, "Q:" + r) - mix(g, "C"))} for r in reads}}


def verdict(x): return "beat" if x["lo"] > 0 else "lose against" if x["hi"] < 0 else "open"


def main():
    src, dest, numbers = sys.argv[1:4]; J = json.load(open(src, encoding="utf-8")); J = J.get("result", J); text = {(m, q["run"], q["id"]): q["text"] for m, v in json.load(open(os.path.join(RUNS, "MEM-R1", "questions.json"), encoding="utf-8")).items() for q in v}
    MOD = {"q17": "qwen3-1.7b", "q4b": "qwen3-4b"}; O = {"made": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "job complete": J["complete"], "rows": len(J["rows"]), "groups": {}}; N = {}
    def put(k, x, unit, how=""): N["r1." + k] = {**(x if isinstance(x, dict) else {"value": x}), "unit": unit, **({"how": how} if how else {})}
    for (s, m), runs in GROUPS.items():
        rows = [r for r in J["rows"] if r["model"] == MOD[m] and r["run"] in runs]; T = {}
        for f in runs: T.update(E.load(f"{RUNS}/MEM-{f}")[2])
        a = f"{s}.{m}"; have = {r["id"] for r in rows}
        if not set(T) <= have: O["groups"][a] = {"missing": f"{len(set(T) - have)} of {len(T)} questions, not evaluated"}; continue
        rows = [r for r in rows if r["id"] in T]; q_ = lambda r: text[r["model"], r["run"], r["id"]]      # noqa: E731
        side = [r["id"] for r in rows if (r["stored"] > 0) != (r["before"] > 0)]
        G = {"control": {"largest difference of the old prompt to the stored score": max(abs(r["stored"] - r["before"]) for r in rows), "questions on the other side of 0": side}, "sign": signs(rows, s == "memora")}
        G["share with the stored scores"] = share([r["stored"] for r in rows if r["kind"] == "present"], [r["stored"] for r in rows if r["kind"] == "past"])
        for p in ("before", "after"):
            e = {k: [sum((r[p] <= 0) == (k != "past") for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows)] for k in ("present", "past", "other")}; w = {k: wilson(*v) if v[1] else None for k, v in e.items()}
            G[p] = {"errors": e, "wilson, percent": w, "range of the scores": {k: [min(z), max(z)] for k in e for z in [[r[p] for r in rows if r["kind"] == k]] if z}, "verdict": "tells them apart" if w["present"][1] < 20 and w["past"][1] < 50 else "does not" if w["past"][0] > 50 else "not decided"}
            for k in e:
                if e[k][1]: put(f"{a}.wrong.{k}.{p}", e[k][0], "questions", f"{k} questions that the router reads wrongly, prompt {'with' if p == 'after' else 'without'} the day"); put(f"{a}.wrongshare.{k}.{p}", {"value": 100 * e[k][0] / e[k][1], "lo": w[k][0], "hi": w[k][1]}, "percent", "Wilson interval"); put(f"{a}.n.{k}", e[k][1], "questions")
            put(f"{a}.sign.{p}", G["sign"][p], "percent", "pairs of a present and a past question in which the present one scores higher; 50 is chance")
        put(f"{a}.sign.difference", G["sign"]["difference"], "points")
        G["rules"] = {n: {k: [sum(f(q_(r)) for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows)] for k in ("present", "past", "other")} for n, f in (("date rule", date_rule), ("word rule", word_rule))}
        for n, v in G["rules"].items():
            for k, (x, y) in v.items():
                if y: put(f"{a}.{n.replace(' ', '')}.readpast.{k}", x, "questions", f"{k} questions that the {n} reads as past, of {y}")
        by = {r["id"]: r for r in rows}; kind = {r["id"]: r["kind"] for r in rows}
        reads = {"stored": {q: by[q]["stored"] > 0 for q in T}, "before": {q: by[q]["before"] > 0 for q in T}, "after": {q: by[q]["after"] > 0 for q in T}, "date rule": {q: not date_rule(q_(by[q])) for q in T}, "word rule": {q: not word_rule(q_(by[q])) for q in T}, "told": {q: kind[q] != "past" for q in T}}
        assert all(T[q]["list"]["B"] == T[q]["list"]["A" if reads["stored"][q] else "P"] for q in T)                                                          # the stored design B is rebuilt from the stored scores
        G["marks"] = marks(T, reads)
        for r in reads:
            for c in ("close", "show"): put(f"{a}.mark.{r.replace(' ', '')}.{c}", G["marks"][r][c], "points", f"mark and route with router '{r}' minus {'closing at once' if c == 'close' else 'showing all notes'}, 17/78 past questions")
        put(f"{a}.close.show", G["marks"]["close"]["show"], "points", "closing at once minus showing all notes")
        z = G["sign"]; good = z["after"]["lo"] > 50; G["outcome"] = "A" if good and G["after"]["verdict"] == "tells them apart" else "B" if good or z["difference"]["lo"] > 0 else "C"; O["groups"][a] = G
    g = O["groups"]; O["outcomes"] = {a: x.get("outcome") for a, x in g.items()}
    O["program sha256"], O["job sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16], hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
    json.dump(O, open(dest, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump({"made": O["made"], "job_sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(), "outcomes": O["outcomes"], "numbers": N}, open(numbers, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    for a, x in g.items():
        if "outcome" not in x: print(a, x); continue
        print(f"== {a}: outcome {x['outcome']} | control {x['control']} | rules {x['rules']}")
        print("   sign", {k: [round(v[z], 1) for z in ("value", "lo", "hi")] for k, v in x["sign"].items()}, "| stored", round(x["share with the stored scores"], 1))
        for p in ("before", "after"): print("  ", p, x[p]["errors"], x[p]["verdict"], {k: v and [round(z, 1) for z in v] for k, v in x[p]["wilson, percent"].items()})
        for r, v in x["marks"].items():
            if r != "questions": print("   marks,", r, {c: [round(z, 1) for z in w.values()] for c, w in v.items()})


if __name__ == "__main__":
    main()
