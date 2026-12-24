"""MEM-R1, second count: own lines, no function of eval_r1.py or eval_cpu.py. Pairs by a double loop, gains from the raw rows, intervals by drawing questions inside each kind (persons on Memora) with random.Random."""
import collections, csv, json, random
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "reading", "MEM-"); J = json.load(open(R + "R1/result.json"))["rows"]; N = json.load(open(R + "R1/numbers.json"))["numbers"]
def pairs(p, q, k): return 100 * sum((a[k] > b[k]) + .5 * (a[k] == b[k]) for a in p for b in q) / (len(p) * len(q))
def table(name):
    """question -> kind, unit, right with all notes, right after closing by the marks made on arrival"""
    T = {}
    if name in ("S1", "S4"):
        for r in csv.DictReader(open(R + name + "/rows.tsv", encoding="utf-8"), delimiter="\t"):
            if r["half"] == "B" and r["design"] in ("all notes", "A close at once"): T.setdefault(r["id"], [r["kind"], r["id"], None, None])[2 if r["design"] == "all notes" else 3] = int(r["grade"] in ("right", "both"))
        return T
    c = json.load(open(R + name + "/cases.json", encoding="utf-8")); a, b = c["designs"].index("P show all"), c["designs"].index("A close on arrival")
    return {i: [{"now": "present"}.get(v["kind"], v["kind"]), v["cluster"], int(v["right"][a]), int(v["right"][b])] for i, v in c["cases"].items() if not v["calibration"]}
def gain(rows, lam, minus):
    """17/78 past questions; the router shows all notes to a question that it reads as past"""
    m = {k: [(x[3] if x[4] else x[2]) - x[minus] for x in rows if x[0] == k] for k in ("present", "past", "other")}; f = lambda v: sum(v) / len(v) if v else 0.0
    return 100 * (61 / 78 * f(m["present"]) + 17 / 78 * f(m["past"]) + lam * f(m["other"]))
bad = 0
def check(key, mine, tol=.05):
    global bad
    v = N[key]["value"]; ok = abs(v - mine) < tol; bad += not ok; print(f"   {key:42s} {v:7.2f} mine {mine:7.2f} {'agrees' if ok else 'DIFFERS'}")
for s, runs, model in (("real.q17", ["S1"], "qwen3-1.7b"), ("real.q4b", ["S4"], "qwen3-4b"), ("validmem.q17", ["S2"], "qwen3-1.7b"), ("memora.q17", ["S3a", "S3b"], "qwen3-1.7b")):
    r = [x for x in J if x["model"] == model and x["run"] in runs]; by = {x["id"]: x for x in r}; p, q, o = ([x for x in r if x["kind"] == k] for k in ("present", "past", "other")); print(s, len(p), len(q), len(o))
    T = {}
    for n in runs: T.update(table(n))
    cnt = collections.Counter(v[0] for v in T.values()); lam = cnt["other"] / (cnt["present"] + cnt["past"]); rnd = random.Random(77)
    for k in ("before", "after"):
        check(f"r1.{s}.sign.{k}", pairs(p, q, k)); check(f"r1.{s}.wrong.present.{k}", sum(x[k] <= 0 for x in p)); check(f"r1.{s}.wrong.past.{k}", sum(x[k] > 0 for x in q))
        rows = [[*v, by[i][k] > 0] for i, v in T.items()]
        for name, minus in (("close", 3), ("show", 2)):
            check(f"r1.{s}.mark.{k}.{name}", gain(rows, lam, minus)); draws = []
            for _ in range(3000):
                if s.startswith("memora"):
                    u = sorted({x[1] for x in rows}); w = [x for c in [rnd.choice(u) for _ in u] for x in rows if x[1] == c]; z = collections.Counter(x[0] for x in w)
                    if not z["present"] or not z["past"]: continue
                    draws.append(gain(w, z["other"] / (z["present"] + z["past"]) if False else lam, minus))
                else: draws.append(gain([rnd.choice(v) for kd in ("present", "past", "other") for v in [[x for x in rows if x[0] == kd]] for _ in v], lam, minus))
            draws.sort(); print(f"       interval printed [{N[f'r1.{s}.mark.{k}.{name}']['lo']:.1f}, {N[f'r1.{s}.mark.{k}.{name}']['hi']:.1f}], mine [{draws[int(.025 * len(draws))]:.1f}, {draws[int(.975 * len(draws)) - 1]:.1f}]")
print("values that differ:", bad)
