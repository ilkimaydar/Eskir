"""MEM-51, second count of what decides: own lines, no function of eval_51.py or eval_cpu.py. From the raw files of each step (rows.tsv or cases.json, routers.json, printed.json) it computes marks minus closing at once and minus all notes with the
model (prompt with the day) and with the date rule as router, the printed mark minus all notes, the errors of the router and the two decisions, and compares them with numbers.json of eval_51.py.
Usage: python3 -B second_count_51.py <results/reading/MEM-51> <its numbers.json>"""
import csv, json, os, random, re, sys
out, N = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8")); J = N["numbers"]; bad = seen = 0; G = {}
YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b"); MONTH = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December) \d|\b\d{1,2} (January|February|March|April|May|June|July|August|September|October|November|December)\b")
def rows(f):
    """[id, kind, unit, right with all notes, right after closing] without calibration questions, and all ids with their kinds"""
    if os.path.exists(f + "/rows.tsv"):
        T = {}
        for r in csv.DictReader(open(f + "/rows.tsv", encoding="utf-8"), delimiter="\t"):
            if r["half"] == "B" and r["design"] in ("all notes", "A close at once"): T.setdefault(r["id"], [r["id"], r["kind"], r["id"].split("|")[1], None, None])[3 if r["design"] == "all notes" else 4] = int(r["grade"] in ("right", "both"))
        return list(T.values()), {i: v[1] for i, v in T.items()}
    c = json.load(open(f + "/cases.json", encoding="utf-8")); a, b = c["designs"].index("P show all"), c["designs"].index("A close on arrival"); v = {i: x for i, x in c["cases"].items() if x["right"]}; k = lambda x: {"now": "present"}.get(x["kind"], x["kind"])      # noqa: E731
    return [[i, k(x), x["cluster"], int(x["right"][a]), int(x["right"][b])] for i, x in v.items() if not x["calibration"]], {i: k(x) for i, x in v.items()}
def value(R, f):
    m = {k: [f(r) for r in R if r[1] == k] for k in ("present", "past", "other")}
    if not m["present"] or not m["past"]: return None
    a = lambda v: sum(v) / len(v) if v else 0.0; return 100 * (61 / 78 * a(m["present"]) + 17 / 78 * a(m["past"]) + LAM * a(m["other"]))      # noqa: E731
def ends(R, f, n=2000):
    u = sorted({r[2] for r in R}); by = {c: [r for r in R if r[2] == c] for c in u}; rnd = random.Random(5); d = [v for _ in range(n) for v in [value([r for c in rnd.choices(u, k=len(u)) for r in by[c]], f)] if v is not None]; d.sort(); return d[int(.025 * len(d))], d[int(.975 * len(d)) - 1]
def check(key, mine, tol=.005):
    global bad, seen
    seen += 1; v = J[key]["value"]; ok = abs(v - mine) <= tol; bad += not ok
    if not ok: print("   DIFFERS", key, v, mine)
for m, mm in (("qwen3-8b", "q8b"), ("phi-4", "phi4")):
    for step, s in (("histories", "real"), ("validmem", "validmem"), ("memora", "memora")):
        f = f"{out}/{m}_{step}"
        if not os.path.exists(f + "/result.json"): print(s, mm, "missing"); continue
        R, kind = rows(f); Q = json.load(open(f + "/routers.json", encoding="utf-8")); p = f + "/printed.json"; pr = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}; n = {k: sum(r[1] == k for r in R) for k in ("present", "past", "other")}; LAM = n["other"] / max(1, n["present"] + n["past"]); a = f"m51.{s}.{mm}"
        past = {"day": lambda i: Q[i]["with the day"] <= 0, "noday": lambda i: Q[i]["without the day"] <= 0, "daterule": lambda i: bool(YEAR.search(Q[i]["text"]) or MONTH.search(Q[i]["text"]))}
        for r, g in past.items():
            check(f"{a}.wrong.past.{r}", sum(not g(i) for i, k in kind.items() if k == "past")); check(f"{a}.wrong.now.{r}", sum(g(i) for i, k in kind.items() if k == "present"))
            h = lambda x, c, g=g: (x[3] if g(x[0]) else x[4]) - x[c]       # noqa: E731
            for name, c in (("close", 4), ("show", 3)): check(f"{a}.mark.{r}.minus.{name}", value(R, lambda x: h(x, c)))
            if r != "noday": lo, hi = ends(R, lambda x: h(x, 4)); G[r, s, mm] = lo > 0; e = J[f"{a}.mark.{r}.minus.close"]; print(f"{a} {r:8s} marks minus closing {e['value']:.1f}, printed [{e['lo']:.1f}, {e['hi']:.1f}], mine [{lo:.1f}, {hi:.1f}]")
        P = [x for x in R if x[0] in pr]
        if P and f"{a}.printed.minus.show" in J:
            keep = LAM; k = {z: sum(r[1] == z for r in P) for z in ("present", "past", "other")}; LAM = k["other"] / max(1, k["present"] + k["past"]); check(f"{a}.printed.minus.show", value(P, lambda x: pr[x[0]]["right"] - x[3])); LAM = keep
for r, d in (("day", "D1"), ("daterule", "D2")): print(d, "sets on which the interval lies above zero with both models:", [s for s in ("real", "validmem", "memora") if G.get((r, s, "q8b")) and G.get((r, s, "phi4"))], "| eval_51:", next(v for k, v in N["decisions"].items() if k.startswith(d) and "fresh" not in k)["sets that count"])
print("values compared", seen, "that differ:", bad)
