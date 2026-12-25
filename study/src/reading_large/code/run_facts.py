"""MEM-24: six ways to treat old notes on real histories (TempReason, facts of Wikidata), one small model for tests and answers, predicted before measured.
1 losses of the model on half A of the subjects; 2 pair tests and router on questions of half B, rates of every design from the recorded ends; 3 predicted
changes with time and SHA-256, once with the losses of half A, once with those that the same model showed on dialogues (MEM-01r1); 4 answers.
Usage: python3 run_facts.py MODEL BITS MINUTES PART/PARTS [losses: present,past,twins] [questions of half B: present,past]"""
import collections, csv, hashlib, json, os, re, sys, time
import numpy as np
import facts_read as X, tr
from lmcore import LM
import router_day

MODEL, BITS, MINUTES = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
K_, N_ = map(int, sys.argv[4].split("/"))
N1 = [int(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "60,40,40").split(",")]
N2 = [int(v) for v in (sys.argv[6] if len(sys.argv) > 6 else "200,100").split(",")]
# MEM-01r1: b is the mean of LongMemEval and BEAM, c comes from the past pairs of LongMemEval
DIALOGUE = {k: json.load(open("losses.json"))[MODEL][k] for k in ("b", "c")}          # GPU job: measured in its first step
os.makedirs("out", exist_ok=True)
T0 = time.time()


def say(*a): print(*a, flush=True)
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def clock(): return f"[{(time.time() - T0) / 60:.1f} min]"


def data():
    """facts and questions of TempReason L2 from the official files, brought into the form of the data step's tables"""
    if os.environ.get("MEM24_LOCAL"):                                  # local test: rows of half A only, cut into two groups by another hash
        d = os.environ["MEM24_LOCAL"]
        f = lambda s: hashlib.sha256(("test" + s).encode()).digest()[0]
        return (*tr.load(d + "/facts_A.tsv", d + "/questions_A.tsv"), lambda s: f(s) < 60, lambda s: f(s) > 190)
    import loaders as L
    F, Q = [], []
    for k in ("train", "val", "test"):
        f, q = L.facts_tempreason(L.fetch(f"tempreason_{k}_l2").decode("utf-8").splitlines())
        F += [(k, *x["key"].split("_")[1:3], x["value"], x["valid_from"], x["valid_to"]) for x in f]
        Q += [(k, *x["did"].split("_")[1:3], x["qid"].split("_")[-1], L._month(re.sub(r"^(\w+) \d+, (\d+)$", r"\1 \2", x["asked_at"])) or x["asked_at"], x["text"], " | ".join(map(str, x["gold"]))) for x in q]
    os.makedirs("work", exist_ok=True)

    def w(n, h, R):
        with open(n, "w", encoding="utf-8") as o:
            o.write("\n".join("\t".join(re.sub(r"[\t\r\n]+", " ", str(x)) for x in r) for r in [h, *R]) + "\n")
    w("work/f.tsv", ["file", "subject", "relation", "sentence", "from", "to"], F)
    w("work/q.tsv", ["file", "subject", "relation", "n", "month", "question", "gold"], Q)
    return (*tr.load("work/f.tsv", "work/q.tsv"), lambda s: X.half(s) == "A", lambda s: X.half(s) == "B")


F, Q, side1, side2 = data()
A, B = X.build(F, Q, side1), X.build(F, Q, side2)
full = X.everything
def rule(x): return tuple(x["closed_by_rule"])


say(f"[{time.time() - T0:.0f} s] usable questions, by what closing by rule does: half A", dict(collections.Counter((x["kind"], X.effect(x, rule(x))) for x in A)),
    "| half B", dict(collections.Counter((x["kind"], X.effect(x, rule(x))) for x in B)))
G1 = {"b": X.draw([x for x in A if x["kind"] == "present" and X.effect(x, rule(x)) == "freed"], N1[0], "one"), "c": X.draw([x for x in A if x["kind"] == "past"], N1[1], "one")}
TWIN = [x for x in G1["b"] if x["P"][-1][1] != x["P"][-2][1] and x["P"][-1][0] > x["P"][-2][0]][:N1[2]]
S2 = {k: X.draw([x for x in B if x["kind"] == k], n, "two")[K_ - 1::N_] for k, n in (("present", N2[0]), ("past", N2[1]))}
ALL2 = S2["present"] + S2["past"]
ex = S2["present"][0]
say("--- example, all notes\n" + X.prompt(ex) + "\n--- pair test when asked\n" + X.pair(ex, *X.tests(ex)[0], True))
say("tests per question", round(float(np.mean([len(X.tests(x)) for x in ALL2])), 2), "| questions of half B in this part", {k: len(v) for k, v in S2.items()})
lm = LM(MODEL, BITS, MINUTES)
out = lm.out
def name(x, S): return f"{x['id']}|read|" + "".join(map(str, S))
def read(x, S): return dict(id=name(x, S), prompt=X.prompt(x, S), max_new=64)
def right(x, S): return float(X.grade(x, out[name(x, S)]) in ("right", "both"))
def odds(x, i, j, w): return f"{x['id']}|{w}|{i}>{j}"


rng = np.random.default_rng(20261224)


def ci(v, draws=10000):
    v = np.asarray(v, float)
    if not len(v):
        return None
    m = v[rng.integers(0, len(v), (draws, len(v)))].mean(1)
    return [round(float(x), 4) for x in (v.mean(), np.quantile(m, .025), np.quantile(m, .975))]


# ------------------------------------------------------------------------------------------------- 1. losses on half A, twins
tw = {x["id"] for x in TWIN}
for i in range(max(map(len, G1.values()))):
    for g, v in G1.items():
        if i < len(v) and i % N_ == K_ - 1:
            x = v[i]
            js = [read(x, full(x)), read(x, rule(x))]
            if x["id"] in tw:
                js += [dict(id=x["id"] + "|twin", prompt=X.prompt(x, twin=True), max_new=64)]
            lm.block(js)
last = lambda x: (len(x["P"]) - 2, len(x["P"]) - 1)
lm.block([dict(id=f"{x['id']}|{n}|arrive", mode="odds", prompt=X.pair(x, *last(x), False, n == "twin")) for x in TWIN if x["id"] + "|twin" in out for n in ("same", "twin")])
OWN, DETAIL = {}, {}
for g, v in G1.items():
    v = [x for x in v if name(x, rule(x)) in out]
    if not v: say("time was up before a question of half A was read"); raise SystemExit(3)
    p, c = [right(x, full(x)) for x in v], [right(x, rule(x)) for x in v]
    d = ci([(z - y) * (1 if g == "b" else -1) for y, z in zip(p, c)])
    OWN[g] = max(0., d[0])
    DETAIL[g] = {"n": len(v), "right with all notes": round(float(np.mean(p)), 4), "right after closing": round(float(np.mean(c)), 4), "loss": d,
                 "names a wrong value, all notes": round(float(np.mean([X.grade(x, out[name(x, full(x))]) in ("wrong", "both") for x in v])), 4)}
t = [x for x in TWIN if x["id"] + "|twin|arrive" in out]
tp, tt = [right(x, full(x)) for x in t], [float(X.grade(x, out[x["id"] + "|twin"], True) in ("right", "both")) for x in t]
DETAIL["twins, dates of the last two facts exchanged"] = {
    "n": len(t), "right on the original": ci(tp), "right on the twin": ci(tt), "right on both": ci([a * b for a, b in zip(tp, tt)]), "same answer on both": ci([float(out[name(x, full(x))] == out[x["id"] + "|twin"]) for x in t]),
    "pair test marks the note with the older date, original": ci([float(out[x["id"] + "|same|arrive"] > 0) for x in t]), "twin": ci([float(out[x["id"] + "|twin|arrive"] > 0) for x in t])}
say(clock(), "losses on half A:")
for k, v in DETAIL.items():
    say("  ", k, v)

# ------------------------------------------------------------------------------------- 2. the same pairs tested at both moments; router
def some(v, n=8): return [v[a:a + n] for a in range(0, len(v), n)]


for w in ("arrive", "ask"):                                            # one sort of prompt after the other: the engine keeps the common instruction
    for v in some(ALL2):
        lm.block([dict(id=odds(x, i, j, w), mode="odds", prompt=X.pair(x, i, j, w == "ask")) for x in v for i, j in X.tests(x)])
for v in some(ALL2, 30):
    lm.block([dict(id=x["id"] + w, mode="odds", prompt=p) for x in v for w, p in (("|router", router_day.with_day(X.question(x), x["u"])), ("|router, no day", router_day.without_day(X.question(x))))])
T2 = [x for x in ALL2 if x["id"] + "|router" in out and x["id"] + "|router, no day" in out and all(odds(x, i, j, w) in out for i, j in X.tests(x) for w in ("arrive", "ask"))]
say(clock(), "tests done for", len(T2), "of", len(ALL2), "questions")


def by_test(x, w): return tuple(k for k in full(x) if not any(i == k and out[odds(x, i, j, w)] > 0 for i, j in X.tests(x)))
def now(x): return out[x["id"] + "|router"] > 0
def safe(x): return x["rel"] in X.SAFE


DESIGN = {"A close at once": lambda x: by_test(x, "arrive"), "E close safe kinds": lambda x: by_test(x, "arrive") if safe(x) else full(x),
          "B mark and route": lambda x: by_test(x, "arrive") if now(x) else full(x), "F mark safe kinds and route": lambda x: by_test(x, "arrive") if now(x) and safe(x) else full(x),
          "C test when asked": lambda x: by_test(x, "ask"), "D test and route": lambda x: by_test(x, "ask") if now(x) else full(x),
          "every older note closed by rule": rule, "by rule, for present questions only": lambda x: rule(x) if x["kind"] == "present" else full(x), "strict list by rule": lambda x: rule(x) if safe(x) else full(x)}
KS = ("present", "past")
ROUTERS = {x["id"]: router_day.record(X.question(x), x["u"], out[x["id"] + "|router"], out[x["id"] + "|router, no day"]) for x in T2}
READS = {i: router_day.readers(r, i.startswith("past")) for i, r in ROUTERS.items()}
MORE = {f"{d}, {r}": (lambda x, w=w, r=r: by_test(x, w) if READS[x["id"]][r] else full(x)) for d, w in (("mark and route", "arrive"), ("test and route", "ask")) for r in ("with the day", "without the day", "date rule", "word rule", "told")}
def mean(v): return float(np.mean(v)) if len(v) else 0.0
def of(v, k): return [x for x in v if x["kind"] == k]


def rates(v, DESIGN=DESIGN):
    share = lambda f, k, e: round(mean([X.effect(x, f(x)) == e for x in of(v, k)]), 4)
    return {d: {"p1": share(f, "present", "freed"), "p2": share(f, "present", "hidden"), "p3": share(f, "past", "hidden")} for d, f in DESIGN.items()}


def account(v, L, base, D_=DESIGN):
    """change in points; base: accuracy on present questions with all notes, which is lost if no right value is left (c1)"""
    return {d: {"present": round(100 * (L["b"] * r["p1"] - base * r["p2"]), 2), "past": round(-100 * L["c"] * r["p3"], 2)} for d, r in rates(v, D_).items()}


BASE = DETAIL["b"]["right with all notes"]
r1, r2 = mean([not now(x) for x in of(T2, "present")]), mean([now(x) for x in of(T2, "past")])
def marks(w):
    """pairs that the test marks: share among facts that had ended when the newer one began and among facts that went on"""
    n = {"ended": [0, 0], "went on": [0, 0]}
    for x in {x["id"].split("|", 1)[1].rsplit("|", 1)[0]: x for x in T2}.values():
        for i, j in X.tests(x):
            k = "went on" if x["ends"][i] > x["P"][j][0] else "ended"
            n[k][0] += 1
            n[k][1] += out[odds(x, i, j, w)] > 0
    return {k: {"pairs": a, "marked": round(b / max(1, a), 4)} for k, (a, b) in n.items()}


STAMP = {"made": utc(), "model": MODEL, "bits": BITS, "part": [K_, N_], "questions": [x["id"] for x in T2], "rates": rates(T2), "router": {"present read as past": round(r1, 4), "past read as present": round(r2, 4)}, "pairs marked": {w: marks(w) for w in ("arrive", "ask")}, "losses of half A": OWN, "losses on dialogues": DIALOGUE,
         "every router": {"rates": rates(T2, MORE), "prediction, losses of half A": account(T2, OWN, BASE, MORE), "prediction, losses on dialogues": account(T2, DIALOGUE, BASE, MORE)},
         "prediction, losses of half A": account(T2, OWN, BASE), "prediction, losses on dialogues": account(T2, DIALOGUE, BASE)}
s = json.dumps(STAMP, sort_keys=True)
SHA = hashlib.sha256(s.encode()).hexdigest()
say("===PREDICTION, written before any question of half B was read:", STAMP["made"], "sha256", SHA, "| router", STAMP["router"], "| pairs marked", STAMP["pairs marked"])
for d, r in STAMP["rates"].items():
    say("  %-38s" % d, r, "| points, own losses", STAMP["prediction, losses of half A"][d], "| losses on dialogues", STAMP["prediction, losses on dialogues"][d])

# ------------------------------------------------------------------------------------- 3. answers: every different list of a question once
turn = [x for i in range(max(len(of(T2, k)) for k in KS)) for k in KS for x in of(T2, k)[i:i + 1]]
for x in turn:
    if not lm.block([read(x, S) for S in dict.fromkeys([full(x), *(f(x) for f in DESIGN.values())])]):
        say("time is up")
        break
R2 = [x for x in turn if name(x, full(x)) in out]


# ------------------------------------------------------------------------------------- amendment 3, point c: the mark is printed behind the note and nothing is hidden
def marked(x):
    """older position -> the first later note whose test on arrival said yes"""
    m = {}
    for i, j in X.tests(x):
        if out[odds(x, i, j, "arrive")] > 0: m[i] = min(j, m.get(i, j))
    return {i: x["P"][j][0] for i, j in m.items()}


def printed(x, m):
    p = X.prompt(x)
    for i, d in m.items():
        a, v = x["P"][i]; line = f"[{a}] user: {X.NOTE[x['rel']].format(v)}"
        assert p.count("\n" + line + "\n") >= 1, line
        p = p.replace("\n" + line + "\n", f"\n{line} (replaced on {d})\n", 1)
    return p


UNTIL, PR, PRINTED = float(os.environ.get("MEM51_PRINT_UNTIL", "inf")), {x["id"]: marked(x) for x in R2}, {}
if time.time() < UNTIL:
    ex = next((x for x in R2 if PR[x["id"]]), None)
    if ex: say("--- example, marks printed\n" + printed(ex, PR[ex["id"]]))
    for x in R2:
        if PR[x["id"]] and not lm.block([dict(id=x["id"] + "|printed", prompt=printed(x, PR[x["id"]]), max_new=64)]): break
    for x in R2:
        k = x["id"] + "|printed" if PR[x["id"]] else name(x, full(x))        # no mark: the list is the one with all notes
        if k in out:
            g = X.grade(x, out[k]); PRINTED[x["id"]] = {"marks": PR[x["id"]], "answer": out[k], "right": float(g in ("right", "both")), "names other value": float(g in ("wrong", "both"))}
else:
    say("the printed mark is left out, the time belongs to the next model")
with open("out/printed.json", "w", encoding="utf-8") as f:
    json.dump(PRINTED, f, ensure_ascii=False, indent=0)
with open("out/routers.json", "w", encoding="utf-8") as f:
    json.dump(ROUTERS, f, ensure_ascii=False, indent=0)
say(clock(), "read", {k: len(of(R2, k)) for k in KS}, "accuracy with all notes", {k: round(100 * mean([right(x, full(x)) for x in of(R2, k)]), 1) for k in KS})
MEAS = {d: {k: [round(100 * v, 2) for v in ci([right(x, f(x)) - right(x, full(x)) for x in of(R2, k)])] for k in KS if of(R2, k)} for d, f in DESIGN.items()}
P1, P2 = account(R2, OWN, BASE), account(R2, DIALOGUE, BASE)
def err(P): return round(mean([abs(P[d][k] - MEAS[d][k][0]) for d in MEAS for k in MEAS[d]]), 2)


for d in DESIGN:
    say("  %-38s" % d, {k: {"measured": MEAS[d][k], "own": P1[d][k], "dialogues": P2[d][k]} for k in MEAS[d]})
ERR = {"own losses": err(P1), "losses on dialogues": err(P2), "nothing changes": round(mean([abs(MEAS[d][k][0]) for d in MEAS for k in MEAS[d]]), 2), "cells": sum(map(len, MEAS.values()))}
say("mean absolute error, points:", ERR)
rows = []
for half_, v in (("A", [x for g in G1.values() for x in g if name(x, rule(x)) in out]), ("B", R2)):
    for x in v:
        for d, S in (("all notes", full(x)), *((d, f(x)) for d, f in (DESIGN.items() if half_ == "B" else [("every older note closed by rule", rule)]))):
            rows.append(dict(id=x["id"], half=half_, rel=x["rel"], kind=x["kind"], facts=len(x["P"]), list="".join(map(str, S)), design=d, effect=X.effect(x, S), grade=X.grade(x, out[name(x, S)])))
with open("out/rows.tsv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
    w.writeheader()
    w.writerows(rows)
with open("out/answers.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=0)
with open("out/items.json", "w", encoding="utf-8") as f:
    json.dump({x["id"]: x for v in (*G1.values(), ALL2) for x in v}, f, ensure_ascii=False)
with open("out/result.json", "w", encoding="utf-8") as f:
    json.dump({"name": "MEM-24_real_histories", "lm": lm.stat(), "losses on half A": DETAIL, "stamp": STAMP, "stamp_sha256": SHA, "answers end": utc(), "measured": MEAS, "predicted on the questions read, own losses": P1,
               "with losses on dialogues": P2, "mean absolute error": ERR, "questions read": {k: len(of(R2, k)) for k in KS},
               "code": {n: hashlib.sha256(open(n, "rb").read()).hexdigest()[:16] for n in ("run_facts.py", "facts_read.py", "lmcore.py", "tr.py", "qtime/judge.py", "router_day.py", "router_rules.py")}}, f, ensure_ascii=False, indent=1, default=str)
say("answers", len(out), lm.stat(), "whole run", clock())
