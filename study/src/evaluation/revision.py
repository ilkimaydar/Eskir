"""Counts that the text prints beside those of intervals.py, from saved answers and lists; no model runs.
 1  published memories of StaleBench (14, two forms of names): how many predictions are too low, how much of the error is bias, the error of two other forecasts (the mean change of the
    other thirteen memories; the cost model without its term for missing notes), how many facts count, how well the order of the memories is predicted
 2  its 45 ways to store and read: regret of choosing by the accuracy that the answers show on the same half, and of one fixed rule, beside the choice by the cost model
 3  published answers of gpt-4o: mean regret between 20 and 30 percent of past questions
 4  thresholds b / (b + c1) of the one-line facts with their intervals, and closing every relation of Wikidata minus closing the relations of the list with these losses; the two losses of
    a model are drawn together, because they come from the same facts
 5  small check: the losses that the predictions used with their numbers of questions, the four rates of every design, other questions for each question about a changed pair, what the
    router read, right answers on the relations that the list leaves open, the error of the prediction by type of question, the design step of the choice on all questions, other cuts of the test and of the router
Usage: python3 revision.py FOLDER_OF_STALEBENCH [FOLDER_OF_RESULTS]      the first is public/stalebench of src/fetch_public.py"""
import collections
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
import published_account as PA                              # noqa: E402

rng = np.random.default_rng(20261225)
GRID, OUT = np.arange(21) / 20, {}
ends = lambda x, k=1.0: [round(k * float(v), 4) for v in np.quantile(np.asarray(x, float), (.025, .975))]        # noqa: E731


def put(name, value, draws=None, k=1.0, **more):
    OUT[name] = {"value": round(k * float(value), 4), **({"lo": ends(draws, k)[0], "hi": ends(draws, k)[1]} if draws is not None else {}), **more}


def drawn(n, size):
    """row 0: every unit once; the other rows: how often each unit is drawn"""
    return np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, size=size)]).astype(float)


# ---------------------------------------------------------------- 1
table, _ = PA.load(f"{REPO}/results")
facts = PA.facts_of(f"{REPO}/release", PA.patterns(f"{REPO}/stalebench/templama.py"))
cache = {}
with gzip.open(f"{REPO}/release/llm_cache.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["model"] in (PA.SEEN, "glm-4.6"):
            cache.setdefault(r["model"], {})[r["prompt"]] = r["text"]
MADE = {dates: PA.made_lists(facts, cache, dates)[0] for dates in (False, True)}
others, every = range(150, len(facts)), range(len(facts))
vb, vc = PA.loss(MADE[False], PA.SEEN, others, "current alone", PA.BOTH), PA.loss(MADE[False], PA.SEEN, others, PA.BOTH, "outdated alone")
assert len(vb) == len(vc) == len(facts) - 150
B = 10000
WF, WL = drawn(150, B), drawn(len(vb), B)
lb, lc = WL @ vb / len(vb), WL @ vc / len(vc)
put("stale.loss.b", lb[0], lb[1:], 100, facts=len(vb))
put("stale.loss.c1", lc[0], lc[1:], 100, facts=len(vc))
CELL = {}
for (nam, pol, arm, m), v in sorted(table.items()):
    if PA.group(pol, arm) != "tested" or m != PA.SEEN:
        continue
    base = table[nam, PA.BASE, "as_is", m]
    k = base["state"] == "both"
    den = np.maximum(WF @ k, 1e-9)
    gain, clean, lost = (WF @ (x * k) / den for x in (v["right"] - base["right"], v["state"] == "clean", v["state"] == "lost"))
    CELL.setdefault(nam, []).append({"memory": (pol, arm), "system": pol not in PA.LADDER, "n": int(k.sum()), "gain": 100 * gain, "pred": 100 * (lb * clean - lc * lost), "only b": 100 * lb * clean})


def rank(x):
    """ranks along the first axis, ties share their mean rank"""
    x = np.asarray(x, float)
    return (x[:, None] > x[None]).sum(1) + ((x[:, None] == x[None]).sum(1) - 1) / 2


def order(p, g):
    a, b_ = rank(p), rank(g)
    a, b_ = a - a.mean(0), b_ - b_.mean(0)
    return (a * b_).sum(0) / np.sqrt((a ** 2).sum(0) * (b_ ** 2).sum(0))


for name, sel in (("short", [("short forms", None)]), ("full", [("full names", None)]), ("both", [("short forms", None), ("full names", None)]), ("sys", [("short forms", True)])):
    g, p, one, rest = [], [], [], []
    for nam, only in sel:
        c = [x for x in CELL[nam] if only is None or x["system"]]
        G = np.array([x["gain"] for x in c])
        g.append(G)
        p.append(np.array([x["pred"] for x in c]))
        one.append(np.array([x["only b"] for x in c]))
        rest.append((G.sum(0) - G) / (len(c) - 1))
    g, p, one, rest = (np.concatenate(x) for x in (g, p, one, rest))
    err, nil = np.abs(g - p).mean(0), np.abs(g).mean(0)
    put(f"stale.{name}.error", err[0], err[1:])
    put(f"stale.{name}.nothing", nil[0])
    put(f"stale.{name}.ratio", err[0] / nil[0], err[1:] / nil[1:], **{"share of draws at or above one half": round(float((err[1:] / nil[1:] >= .5).mean()), 3)})
    put(f"stale.{name}.low", (g[:, 0] > p[:, 0]).sum(), of=len(g))
    put(f"stale.{name}.signed", (g - p).mean(0)[0], (g - p).mean(0)[1:])
    e1, er = np.abs(g - one).mean(0), np.abs(g - rest).mean(0)
    put(f"stale.{name}.onlyb", e1[0], e1[1:])
    put(f"stale.{name}.onlyb.less", err[0] - e1[0], (err - e1)[1:])
    put(f"stale.{name}.mean.error", er[0], er[1:])
    put(f"stale.{name}.mean.ratio", err[0] / er[0], err[1:] / er[1:])
    if name in ("short", "full", "sys"):
        put(f"stale.{name}.order", order(p[:, :1], g[:, :1])[0], [float(order(p[:, i:i + 1], g[:, i:i + 1])[0]) for i in range(1, 2001)])
for nam, key in (("short forms", "short"), ("full names", "full")):
    n = {x["n"] for x in CELL[nam]}
    assert len(n) == 1 and len(CELL[nam]) == 14
    put(f"stale.{key}.facts", n.pop())

# ---------------------------------------------------------------- 2  as in intervals.py, part C, with two rivals of the choice
st = lambda r: "lost" if r["current@5_text"] == 0 else "both" if r["contamination@5_text"] > 0 else "clean"        # noqa: E731
M = {}
for f in sorted(glob.glob(f"{REPO}/results/stalebench_sysreader_*.json")):
    d = json.load(open(f, encoding="utf-8"))
    for pol, arms in d["by_config"]["anchor_free"].items():
        for arm, a in arms.items():
            M.setdefault((pol if "(" not in pol else f"{pol} [{os.path.basename(f)[23:-5]}]", arm), ([st(r) for r in a["retrieval_records"]], np.array([r["correct"] for r in a["readers"][PA.SEEN]["records"]], float)))
keys = [k for k in M if "oracle" not in k[0] and k[1] != "read_keyed" and not (k[0] == "time-rerank" and k[1] == "as_is")]
bs, br = M[PA.BASE, "as_is"]
z = np.array([i for i in range(150) if bs[i] == "both"])
R = np.array([M[k][1] for k in keys])[:, z]
C, L = (np.array([[x == w for x in M[k][0]] for k in keys], float)[:, z] for w in ("clean", "lost"))
gain, base = (M[PA.CLEAN, "as_is"][1] - br)[z], br[z]
fixed = keys.index(("fuzzy-key", "as_is"))


def halves(n, splits):
    m = np.zeros((splits, n), bool)
    for i in range(splits):
        m[i, rng.permutation(n)[: (n + 1) // 2]] = True
    return m


def ways(w, H):
    """regret on the scored half: choice by the cost model, by the accuracy of the other half, always overwriting by similar name, storing everything"""
    out = 0
    for h in (H, ~H):
        a, s = h * w, ~h * w
        A, S = a / np.maximum(a.sum(1, keepdims=True), 1e-9), s / np.maximum(s.sum(1, keepdims=True), 1e-9)
        pred, seen, m = np.maximum(A @ gain, 0)[:, None] * (A @ C.T) - (A @ base)[:, None] * (A @ L.T), A @ R.T, S @ R.T
        pick = lambda x: (lambda t: (m * t).sum(1) / t.sum(1))(x >= x.max(1, keepdims=True) - 1e-12)                 # noqa: E731  ties are shared
        out = out + np.array([(m.max(1) - v).mean() for v in (pick(pred), pick(seen), m[:, fixed], S @ base)]) / 2
    return 100 * out


one, H = np.mean([ways(np.ones(len(z)), halves(len(z), 5000)) for _ in range(4)], 0), halves(len(z), 200)      # 20,000 halves, so that the first decimal no longer moves
dr = np.array([ways(rng.multinomial(len(z), [1 / len(z)] * len(z)).astype(float), H) for _ in range(2000)])
put("ways.n", len(keys))
for i, k in enumerate(("chosen", "measured", "similar", "store")):
    put(f"ways.{k}", one[i], dr[:, i])
put("ways.measured.minus.chosen", one[1] - one[0], dr[:, 1] - dr[:, 0])
put("ways.similar.minus.chosen", one[2] - one[0], dr[:, 2] - dr[:, 0])

# ---------------------------------------------------------------- 3
reg = collections.defaultdict(dict)
for r in csv.DictReader(open("results/paper/regret.csv", encoding="utf-8")):
    reg[r["design"]][round(100 * float(r["past_share"]))] = float(r["regret"])
for key, name in (("chosen", "chosen by the model"), ("show", "always show"), ("close", "always close")):
    put(f"near.{key}", np.mean([reg[name][s] for s in (20, 25, 30)]))
    put(f"at25.{key}", reg[name][25])

# ---------------------------------------------------------------- 4
own, out = [], []
for r in csv.DictReader(gzip.open("results/facts/MEM-38b/questions.tsv.gz", "rt", encoding="utf-8"), delimiter="\t"):
    own.append(int(r["own_rank_rel"]))
    out.append(int(r["outdated_rank_rel"]))
own, out = np.array(own), np.array(out)
rate = lambda k: (((out > 0) & (out <= k) & (own > k)).mean(), (own <= k).mean())                 # noqa: E731  questions freed and lost if the first k relations are closed; the list holds seven
(fa, la), (fl, ll) = rate(10), rate(7)
put("list.ratio", (fa - fl) / (la - ll))
THR = []
for m, key in (("glm-4.6", "glm"), (PA.SEEN, "q25")):
    for dates in (False, True):
        b, c = PA.loss(MADE[dates], m, every, "current alone", PA.BOTH), PA.loss(MADE[dates], m, every, PA.BOTH, "outdated alone")
        assert len(b) == len(c) == len(facts) == 468
        W = drawn(468, B) / 468
        bb, cc = np.maximum(W @ b, 0), W @ c
        t, d = bb / (bb + cc), 100 * (bb * (fa - fl) - cc * (la - ll))
        name = f"{key}.{'year' if dates else 'bare'}"
        put(f"threshold.{name}", t[0], t[1:], b=round(100 * float(bb[0]), 3), c1=round(100 * float(cc[0]), 3))
        put(f"list.{name}", -d[0], -d[1:])                  # positive: the list gains more
        put(f"harm.{name}", cc[0] / bb[0] if bb[0] else float("inf"))
        reader, form = {"glm": "GLM-4.6", "q25": "Qwen2.5-14B"}[key], "year printed" if dates else "no dates"
        THR.append({"name": f"{reader}, {form}", "reader": reader, "form": "one-line facts, " + form, "past": 0.0, "limit": round(float(t[0]), 6), "lo": ends(t[1:])[0], "hi": ends(t[1:])[1]})
g4 = json.load(open("results/paper/threshold.json", encoding="utf-8"))["ways"]["classes of the source"]
THR += [{"name": n, "reader": "gpt-4o", "form": "whole sessions, dates", "past": p, "limit": v, "lo": iv[0], "hi": iv[1]} for n, p, v, iv in (("gpt-4o, sessions", 0.0, g4["threshold"], g4["threshold interval"]), ("gpt-4o, 22% past", g4["share of past questions"], g4["limit"], g4["limit interval"]))]

# ---------------------------------------------------------------- 5
RUNS, CASES = {}, {}
for s_ in ("S1", "S2", "S3a", "S3b"):
    s, m, T, used, C_ = E.load(f"results/reading/MEM-{s_}")
    if s in RUNS:
        RUNS[s][0].update(T)
        RUNS[s][1]["own"] = E.pooled(RUNS[s][1]["own"], used["own"])
        CASES[s].update(C_)
    else:
        RUNS[s], CASES[s] = [T, used], dict(C_ or {})
KIND, SET = {"now": "present", "past": "past", "other": "other"}, {"real histories": "Real histories", "ValidMem": "ValidMem", "Memora": "Memora"}
NAME = {"A": "Close at once", "B": "Mark and route", "C": "Test when asked", "D": "Test and route", "E": "Close listed kinds", "F": "Mark listed kinds and route"}
rates, losses = [], []
sums = collections.Counter()
cells = collections.defaultdict(lambda: [[], []])
for s, (T, used) in RUNS.items():
    n = collections.Counter(x["kind"] for x in T.values())
    put(f"small.{s}.other.per.pair", sum(x["kind"] == "other" and not x["cal"] for x in T.values()) / sum(x["kind"] != "other" and not x["cal"] for x in T.values()))
    for d in E.plans(T)[1:]:
        r = {"set": SET[s], "design": NAME[d]}
        for k, col, e in (("now", "p1", "f"), ("now", "p2", "h"), ("past", "p3", "h"), ("other", "p4", "h")):
            r[col] = round(sum(x["effect"][d] == e for x in T.values() if x["kind"] == k) / n[k], 6) if n[k] else ""
        rates.append(r)
        for which in ("own", "other sets"):
            qs = [q for q in T if not (which == "own" and T[q]["cal"])]
            for k in E.KINDS:
                x = E.cell(T, qs, d, k, used[which])
                if x:
                    cells[which, k][0].append(abs(x["error"]))
                    cells[which, k][1].append(abs(x["measured"]))
    for q, x in T.items():                                  # what the router read, from its stored score; above zero means a question about the present
        if s in CASES and CASES[s] and x["kind"] in KIND:
            sums[KIND[x["kind"]], "read as present"] += float(CASES[s][q]["router"]) > 0
            sums[KIND[x["kind"]], "n"] += 1
            sums[s, "marks set aside"] += float(CASES[s][q]["router"]) <= 0
            sums[s, "n"] += 1
    L = used["own"]
    losses.append({"set": SET[s], "questions": "own", **{k: "" if k in ("c1", "c0") and s == "real histories" else round(100 * float(L[k]), 4) for k in ("b", "c1", "c", "c0")}, "n_now": L["from"]["now"], "n_past": L["from"]["past"], "n_other": L["from"]["other"]})
    O = used["other sets"]
    losses.append({"set": SET[s], "questions": "development", **{k: "" if k in ("c1", "c0") and s == "real histories" else round(100 * float(O[k]), 4) for k in ("b", "c1", "c", "c0")}, "n_now": "", "n_past": "", "n_other": ""})
for (a, b_), v in sums.items():
    put(f"router.{a}.{b_}", v)
for (which, k), (e, g) in cells.items():
    put(f"small.{which}.{KIND[k]}.error", np.mean(e), cells=len(e))
    put(f"small.{which}.{KIND[k]}.nothing", np.mean(g))
    put(f"small.{which}.{KIND[k]}.ratio", np.mean(e) / np.mean(g))

# the ratio of the errors on past questions alone, with its interval; units are drawn again within each set
for which in ("own", "other sets"):
    er, no = [], []
    for s, (T, used) in RUNS.items():
        v = [x for x in T.values() if x["kind"] == "past" and not (which == "own" and x["cal"])]
        cl = sorted({x["cluster"] for x in v})
        w = drawn(len(cl), 20000)[:, [cl.index(x["cluster"]) for x in v]]
        den = np.maximum(w.sum(1), 1e-9)
        for d in E.plans(T)[1:]:
            g, h = (w @ np.array(y, float) / den for y in ([x["right"][d] - x["right"]["P"] for x in v], [x["effect"][d] == "h" for x in v]))
            er.append(100 * np.abs(g + used[which]["c"] * h))
            no.append(100 * np.abs(g))
    er, no = np.mean(er, 0), np.mean(no, 0)
    assert abs(er[0] - OUT[f"small.{which}.past.error"]["value"]) < 0.01
    put(f"small.{which}.past.ratio", er[0] / no[0], er[1:] / no[1:], questions=sum(x["kind"] == "past" and not (which == "own" and x["cal"]) for T, _ in RUNS.values() for x in T.values()))

# lead of the choice (losses from the development sets) over showing all notes, on all questions that were read
lead = []
for s, (T, used) in RUNS.items():
    PL, qs = E.plans(T), list(T)
    cl = sorted({T[q]["cluster"] for q in qs})
    lam = sum(T[q]["kind"] == "other" for q in qs) / sum(T[q]["kind"] != "other" for q in qs)
    W = drawn(len(cl), 20000)
    G = {}
    for k in E.KINDS:
        v = [T[q] for q in qs if T[q]["kind"] == k]
        w = W[:, [cl.index(x["cluster"]) for x in v]] if v else None
        for d in PL:
            G[d, k] = np.zeros(len(W)) if not v else (w @ np.array([x["right"][d] - x["right"]["P"] for x in v])) / np.maximum(w.sum(1), 1e-9)
    pr = {(d, k): (lambda x: x["predicted"] / 100 if x else 0.0)(E.cell(T, qs, d, k, used["other sets"])) for d in PL for k in E.KINDS}
    pick = np.array([(1 - GRID) * pr[d, "now"] + GRID * pr[d, "past"] + lam * pr[d, "other"] for d in PL]).argmax(0)
    lead.append(100 * np.mean([(1 - p) * G[PL[i], "now"] + p * G[PL[i], "past"] + lam * G[PL[i], "other"] for p, i in zip(GRID, pick)], 0))
    put(f"lead.all.{s}", lead[-1][0], lead[-1][1:])
lead = np.mean(lead, 0)
put("lead.all", lead[0], lead[1:], questions=sum(len(T) for T, _ in RUNS.values()))

# real histories: right answers on the relations that the list leaves open and on those that it closes
items = {r["id"]: r["rel"] for r in csv.DictReader(open("results/reading/MEM-S1/rows.tsv", encoding="utf-8"), delimiter="\t") if r["half"] == "B"}
T = RUNS["real histories"][0]
for k in ("now", "past"):
    for name, sel in (("open", lambda q: items[q] in ("P39", "P54", "P108")), ("listed", lambda q: items[q] not in ("P39", "P54", "P108"))):
        v = [T[q] for q in T if T[q]["kind"] == k and sel(q)]
        put(f"real.{name}.{KIND[k]}", len(v), **{NAME.get(d, "Show all"): int(sum(x["right"][d] for x in v)) for d in "PAE"})

# other cuts of the test on arrival and of the router, from the stored log-odds: at zero, as in the runs, and at the best cut, which is chosen on the same notes and therefore an upper value
def above(x, y):
    """share of pairs in which a value of x is larger than one of y, ties count half"""
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[None]
    return float((x > y).mean() + (x == y).mean() / 2)


for s in ("ValidMem", "Memora"):
    old, need, ask = [], [], {"now": [], "past": [], "other": []}
    for x in CASES[s].values():
        ask[x["kind"]].append(float(x["router"]))
        top = {int(k): max(float(v) for _, v in y) for k, y in x["each"]["arrive"] if y}
        score = lambda i: top.get(x["rows"][i], -np.inf)    # noqa: E731, B023  a note without a partner is never marked
        here = lambda g: [i for i in g if x["rows"][i] in {int(k) for k, _ in x["each"]["arrive"]}]      # noqa: E731, B023
        outdated = {i for g in x["outdated"] for i in here(g)} if x["kind"] == "now" else set()
        old += [score(i) for i in sorted(outdated)]
        need += [score(i) for i in sorted({i for g in x["needed"] for i in here(g)} - outdated)]
    old, need = np.array(old), np.array(need)
    cuts = [0.0, *sorted({v for v in (*old, *need) if np.isfinite(v)})]
    diff = [(old > c).mean() - (need > c).mean() for c in cuts]
    put(f"cut.{s}.found", (old > 0).mean(), notes=len(old))
    put(f"cut.{s}.false", (need > 0).mean(), notes=len(need))
    put(f"cut.{s}.zero", diff[0])
    put(f"cut.{s}.best", max(diff), at=round(float(cuts[int(np.argmax(diff))]), 1))
    put(f"cut.{s}.router", above(ask["now"], ask["past"]))

json.dump(OUT, open(os.path.join(SAVE, "revision.json"), "w", encoding="utf-8"), indent=1)
for name, rows in (("check_rates.csv", rates), ("check_losses.csv", losses), ("limits.csv", THR)):
    with open(os.path.join(SAVE, name), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
for k, v in OUT.items():
    print(k, "|", v)
for r in rates + losses + THR:
    print(r)
