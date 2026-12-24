"""MEM-27, 28: four designs on one set of dialogues with one small model on a CPU: the model tests the pairs, routes the questions and answers them. The two designs by
kind of fact are left out here (in the rehearsal MEM-27r the model named no kind for any of 187 marks). A design that is told whether a question looks back is a lookup.
Order inside the run: tests, rates from labels, first prediction (losses measured on other sets), answers of a calibration third, second prediction (losses of
this third), answers of the rest. Both predictions are printed with time and SHA-256 before the answers that they speak about.
Only labelled notes among the candidates are tested: all four rates and every list that the account distinguishes depend on them alone.
MINUTES is the time of the whole run. Tests stop when the rest of the time is needed to read the questions that were tested; this is decided by lengths and clock, before any answer.
Usage: python3 run_dialogues.py SET MODEL BITS MINUTES PART/PARTS NOW,PAST,OTHER [--plan SHA256 of PLAN_SEALED.md]
SET: longmemeval (opened), validmem or memora (sealed: plan and amendment have to lie in this folder, and their joint hash has to be the given one)"""
import collections, hashlib, json, os, sys, time
from os.path import commonprefix
import numpy as np
from lmcore import LM, STUB
from memeval.answer import messages as reader_messages
from memeval.embed import Cached, HashEmbedder, OnnxMiniLM
from memeval.extract import load_prompts
from qtime import experiment as X, items as I, sets, study, waiting
from qtime.judge import EngineJudge

SET, MODEL, BITS, MINUTES = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
K_, N_ = map(int, sys.argv[5].split("/"))
NOW, PAST, OTHER = map(int, sys.argv[6].split(","))
CAND, DEPTH, TESTS, GATE, SHOW, BUDGET, CAL = 30, 20, 3, 0.25, 10, 1500, 1 / 3
os.makedirs("out", exist_ok=True)
T0 = time.time()
def say(*a): print(*a, flush=True)
def utc(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def clock(): return f"[{(time.time() - T0) / 60:.1f} min]"


PLAN = None
if SET in ("validmem", "memora"):                                       # the lock: no plan with the agreed hash, no data
    want = sys.argv[sys.argv.index("--plan") + 1] if "--plan" in sys.argv else ""
    texts = ("PLAN_SEALED.md", "PLAN_SEALED_AMENDMENT_1.md")
    PLAN = hashlib.sha256(b"".join(open(p, "rb").read() for p in texts)).hexdigest() if all(map(os.path.exists, texts)) else "no plan"
    if STUB or PLAN == "no plan" or len(want) != 64 or PLAN != want:
        raise SystemExit(f"{SET} is sealed: plan and amendment in this folder have the hash {PLAN[:16]}, asked for was {want[:16] or 'none'}; a test with the stand-in model never opens it")
import loaders as L                                                     # noqa: E402

if SET == "longmemeval":
    from memeval.datasets import _labels, fetch, longmemeval
    D, Q = longmemeval(os.environ.get("MEM27_LME") or fetch("longmemeval_s_cleaned.json", "work"))
    ts = sets.longmemeval_set(D, Q, {k: v["kind"] for k, v in _labels(None).items()})
elif SET == "validmem":
    ts = sets.validmem_set(L.parse_validmem(L.load_json(L.fetch("validmem"))))
else:
    ts = sets.memora_set(L.parse_memora(L.fetch("memora"), periods=("monthly", "quarterly")), L.memora_asof_questions)
LOSSES = json.load(open("losses.json", encoding="utf-8"))[MODEL]          # measured before, on other sets: b, c1, c, c0 and where they come from
say(clock(), ts.name, ts.counts(), "| plan", PLAN, "| losses", LOSSES)

# questions: a fixed draw by hash; past questions of the source come before those that we made; persons or cases in turn
grown = {q.qid for q in ts.Q if q.qid in ts.made and sets.grows_with_calendar(q.text, [*q.gold_aliases, q.gold, *q.future_values])}      # "As of" questions of ours whose old value grows with the calendar
pick = []
for k, n in (("now", NOW), ("past", PAST), ("other", OTHER)):
    v = I.order_by_hash([q for q in ts.Q if ts.kind[q.qid] == k and q.qid not in grown], lambda q: q.qid, "cpu draw")
    v.sort(key=lambda q: q.qid in ts.made)
    if ts.unit == "person":
        by = collections.defaultdict(list)
        for q in v:
            by[q.cluster].append(q)
        v = [w[i] for i in range(max(map(len, by.values()), default=0)) for _, w in sorted(by.items()) if i < len(w)]
    pick += v[:n][K_ - 1::N_]
ts.Q = pick
say("left out, the old value grows with the calendar:", len(grown), "of", len(ts.made), "questions made by us")
ts.D = {q.did: ts.D[q.did] for q in pick}
emb = Cached(HashEmbedder(256)) if STUB else Cached(OnnxMiniLM())
cases = X.candidates(ts, emb, CAND, DEPTH, TESTS, log=say, labelled_only=True)
plain = {c.q.qid: study.context(c, set(), SHOW, BUDGET) for c in cases}
pop = X.population(ts, cases, plain)
cases = [c for c in cases if c.q.qid in pop]                            # only questions that count are tested and read
for c in cases:                                                         # arrival: only labelled notes among the candidates that may be hidden, at most five partners, the most similar ones
    near = set(map(int, c.rows[:DEPTH]))
    c.arrive = {r: sorted(v, key=lambda x: -x[1])[:5] for r, v in c.arrive.items() if r in near}
turn = [c for i in range(len(cases)) for k in X.KINDS for c in [x for x in cases if pop[x.q.qid] == k][i:i + 1]]
say(clock(), "questions that count", dict(collections.Counter(pop.values())), "| embedded texts", emb.n, "| notes per store, median", int(np.median([c.size for c in cases])),
    "| tests on arrival", sum(len(v) for c in cases for v in c.arrive.values()), "| when asked, upper value", sum(len(c.ask) for c in cases))
lm = LM(MODEL, BITS, MINUTES - (time.time() - T0) / 60)
judge = EngineJudge(lm.e)
if STUB:
    from qtime.judge import StubJudge
    judge = StubJudge()


def some(v, n): return [v[a:a + n] for a in range(0, len(v), n)]


INFO = {m: {"comparisons": 0, "seconds": 0.0} for m in ("arrive", "ask")}
DES = {d: s for d, s in X.DESIGNS.items() if "by kind" not in s}
prompts, speed = load_prompts(), lm.speed.get("read_tokens_per_s") or 1e9


def reading_time(cs):
    """seconds that all different lists of these questions will need: characters / 4.2 as tokens, common beginnings are kept by the engine, 14 tokens written at a sixth of the speed
    (14.3 s per list for the questions of MEM-27r, where 12.1 were measured: a sixth on the careful side)"""
    ctx = [plain, *X.contexts(cs, DES, 0.0, SHOW, BUDGET).values(), *X.by_labels(ts, cs, SHOW, BUDGET).values()]
    n, last = 0.0, ""
    for c in cs:
        for text in sorted({reader_messages(c.q, x[c.q.qid], prompts)[0]["content"] for x in ctx}):
            n, last = n + (len(text) - len(commonprefix([text, last]))) / 4.2 + 6 * 14, text
    return n / speed


router, tested, need, t_test, drawn = {}, [], 0.0, 0.0, len(turn)
for part in some(turn, 20):
    t = time.time()
    for moment in ("arrive", "ask"):
        r = study.score_with_model(part, judge, DEPTH, moment, labelled_only=True, gate=GATE, tests=10 ** 9 if moment == "arrive" else TESTS)
        INFO[moment]["comparisons"] += r["comparisons"]
        INFO[moment]["seconds"] = round(INFO[moment]["seconds"] + r["seconds"], 1)
    odds = judge.present([c.q.text for c in part])
    router.update({c.q.qid: round(float(v), 3) for c, v in zip(part, odds)})
    for m in ("arrive", "ask"):
        study.route(part, m, {q: v > 0 for q, v in router.items()}, m + "+router")
    tested, need, t_test = tested + part, need + reading_time(part), t_test + time.time() - t
    left, one_more = lm.stop - time.time(), 20 / len(tested) * (t_test + need)
    if len(tested) < drawn and need + one_more > left:
        say(clock(), "tests stop here, the rest of the time is for reading")
        break
turn = tested
INFO.update({"questions drawn that count": drawn, "tested": len(turn), "seconds for tests": round(t_test, 1), "seconds expected for reading": round(need, 1)})
say(clock(), "tests", INFO, "| router: now read as past, past read as now", X.reading_errors({c.q.qid: pop[c.q.qid] for c in turn}, router))
P = "P show all"
CTX = {P: plain, **X.contexts(turn, DES, 0.0, SHOW, BUDGET), **X.by_labels(ts, turn, SHOW, BUDGET)}
of = lambda ids: {q: pop[q] for q in ids}                               # noqa: E731


def rates(ids):
    p, cs = of(ids), [c for c in turn if c.q.qid in ids]
    return {d: {k: round(v, 4) for k, v in vars(X.rates(p, cs, by)[0]).items()} for d, by in CTX.items()}


def predict(R, los):
    k = waiting.Costs(b=los["b"], c=los["c"], c0=los["c0"], c1=los["c1"])
    return {d: {a: round(100 * v, 2) for a, v in waiting.gains(waiting.Rates(**r), k).items()} for d, r in R.items()}


def stamp(what, ids, los):
    R = rates(ids)
    o = {"made": utc(), "what": what, "set": ts.name, "model": MODEL, "bits": BITS, "part": [K_, N_], "plan": PLAN, "losses": los, "questions": sorted(ids), "rates": R, "prediction, points": predict(R, los)}
    s = hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
    say(f"===PREDICTION ({what}), written before these questions were read: {o['made']} sha256 {s}")
    for d in R:
        say("  %-36s" % d, R[d], o["prediction, points"][d])
    return {**o, "sha256": s}


ids = [c.q.qid for c in turn]
first = [q for k in X.KINDS for v in [[q for q in ids if pop[q] == k]] for q in v[:round(CAL * len(v))]]          # the calibration third, every kind of question
rest = [q for q in ids if q not in set(first)]
STAMPS = [stamp("losses from other sets", set(ids), {k: LOSSES[k] for k in ("b", "c1", "c", "c0")})]


def save(name, x):
    """written at once, so that a fault in the evaluation at the end cannot cost an answer or a test"""
    with open("out/" + name, "w", encoding="utf-8") as f:
        json.dump(x, f, ensure_ascii=False, indent=0, default=str)


save("tests.json", {"router": router, "each": {c.q.qid: {m: [[int(k), [[r, X.finite(z)] for r, z in v]] for k, v in c.each[m].items()] for m in ("arrive", "ask")} for c in turn}, "kinds": {q: pop[q] for q in ids}, "stamps": STAMPS})
at = {c.q.qid: c for c in turn}
out = lm.out


def key(q, d): return f"{q}|" + hashlib.sha256(CTX[d][q].text.encode()).hexdigest()[:10]


def read(qs):
    for q in qs:
        js = {key(q, d): dict(id=key(q, d), prompt=reader_messages(at[q].q, CTX[d][q], prompts)[0]["content"], max_new=64) for d in CTX}
        if not lm.block(list(js.values())):
            say("time is up")
            return


def right(q, d): return float(ts.right(at[q].q, out[key(q, d)]))
def mean(v): return float(np.mean(v)) if len(v) else 0.0


read(sorted(first, key=ids.index))
done = [q for q in first if key(q, P) in out]
L1, L2 = "L wait, by labels", "L close, by labels"                      # wait: the older note is hidden for now questions; close: for all, so past questions lose it
one = lambda k: [q for q in done if pop[q] == k]                        # noqa: E731
own = {"b": max(0., mean([right(q, L1) - right(q, P) for q in one("now")])), "c": max(0., mean([right(q, P) - right(q, L2) for q in one("past")])), "c1": mean([right(q, P) for q in one("now")]), "c0": mean([right(q, P) for q in one("other")])}
own["from"] = {k: len(one(k)) for k in X.KINDS}
save("answers_first_third.json", out)
say(clock(), "calibration third read:", own["from"], {k: round(v, 4) for k, v in own.items() if k != "from"})
STAMPS.append(stamp("losses from a third of this set", set(rest), own))
read(rest)
save("answers.json", out)
save("stamps.json", STAMPS)
lm.tell()
done = [q for q in ids if key(q, P) in out]
rng, unit = np.random.default_rng(20261224), {q: at[q].q.cluster for q in ids}


def ci(qs, f, draws=10000):
    """mean of f over questions with a 95 percent interval; cases or persons are resampled whole"""
    cl = sorted({unit[q] for q in qs})
    if not cl:
        return None
    s, m = np.zeros(len(cl)), np.zeros(len(cl))
    for q in qs:
        s[cl.index(unit[q])] += f(q)
        m[cl.index(unit[q])] += 1
    w = rng.integers(0, len(cl), (draws, len(cl)))
    b = s[w].sum(1) / m[w].sum(1)
    return [round(100 * float(x), 2) for x in (s.sum() / m.sum(), np.quantile(b, .025), np.quantile(b, .975))]


REP = {}
for name, qs, st in (("all, losses from other sets", done, STAMPS[0]), ("rest, losses from a third of this set", [q for q in done if q in set(rest)], STAMPS[1])):
    p = predict(rates(set(qs)), st["losses"])
    M = {d: {k: ci([q for q in qs if pop[q] == k], lambda q: right(q, d) - right(q, P)) for k in X.KINDS if any(pop[q] == k for q in qs)} for d in (*DES, L2, L1)}
    e = {"prediction": round(mean([abs(p[d][k] - M[d][k][0]) for d in M for k in M[d]]), 2), "nothing changes": round(mean([abs(M[d][k][0]) for d in M for k in M[d]]), 2), "cells": sum(map(len, M.values()))}
    REP[name] = {"questions": dict(collections.Counter(pop[q] for q in qs)), "accuracy, all notes": {k: ci([q for q in qs if pop[q] == k], lambda q: right(q, P)) for k in X.KINDS}, "predicted": {d: p[d] for d in M}, "measured": M, "mean absolute error, points": e}
    say(clock(), name, REP[name]["questions"], "accuracy with all notes", REP[name]["accuracy, all notes"], "| mean absolute error", e)
    for d in M:
        say("  %-36s" % d, {k: {"measured": M[d][k], "predicted": p[d][k]} for k in M[d]})
def effect(q, d):
    """what a design does to a question, from labels: f all outdated notes gone and the needed one kept (now), h the needed note hidden, s nothing that counts"""
    needed, outdated = study.state(at[q], CTX[d][q])
    return "h" if not needed else "f" if pop[q] == "now" and not outdated else "s"


names = {q: "".join(str(int(sets.says_other_value(at[q].q, out[key(q, d)]))) for d in CTX) for q in done}
pack = {c.q.qid: {"kind": pop[c.q.qid], "made": c.q.qid in ts.made, "cluster": c.q.cluster, "type": c.q.qtype, "size": c.size, "router": router[c.q.qid], "needed": c.groups(), "outdated": c.groups("superseded"), "shown": study.shown(c, plain[c.q.qid]), "rows": c.rows.tolist(),
                  "each": {m: [[int(k), [[r, X.finite(z)] for r, z in v]] for k, v in c.each[m].items()] for m in ("arrive", "ask")}, "keys": [key(c.q.qid, d).split("|")[-1] for d in CTX], "effect": "".join(effect(c.q.qid, d) for d in CTX), "calibration": c.q.qid in set(first),
                  "right": "".join(str(int(right(c.q.qid, d))) for d in CTX) if c.q.qid in names else "", "names other value": names.get(c.q.qid, "")} for c in turn}
with open("out/cases.json", "w", encoding="utf-8") as f:
    json.dump({"designs": list(CTX), "cases": pack}, f, ensure_ascii=False, default=str)
with open("out/result.json", "w", encoding="utf-8") as f:
    json.dump({"name": "MEM-27_dialogues", "set": ts.name, "counts": ts.counts(), "lm": lm.stat(), "embedding": emb.name, "settings": dict(candidates=CAND, depth=DEPTH, tests=TESTS, gate=GATE, shown=SHOW, budget=BUDGET), "tests": INFO,
               "stamps": STAMPS, "answers end": utc(), "report": REP, "code": {n: hashlib.sha256(open(n, "rb").read()).hexdigest()[:16] for n in ("run_dialogues.py", "lmcore.py", "qtime/study.py", "qtime/experiment.py", "qtime/sets.py", "qtime/judge.py")}}, f, ensure_ascii=False, indent=1, default=str)
say("answers", len(out), lm.stat(), "whole run", clock())
