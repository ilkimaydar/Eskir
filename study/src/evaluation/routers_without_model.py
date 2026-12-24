"""Two routers without a model, counted from stored answers; added after all results were known, when a blind reader had asked for them. No model runs.
 date rule  a question concerns the past if it names a year from 1900 to 2099, a month beside a number, or a date in digits with its year
 word rule  the same, or if it holds one of the words was, were, did, had, used to, previous, previously, before, former, formerly, earlier, original, originally, initial, initially,
            first, last time
Marks are those that the test made on arrival. If the rule takes a question for one about the past, all notes are shown, otherwise the marked ones are hidden; both lists of every
question were read by the runs, so every design of this kind can be scored without a new answer.
 1  what the rules read, on all questions of the small check (the texts come from the run program for the real histories and from the public files of ValidMem and Memora for the rest)
 2  change in accuracy against showing all notes, against closing at once and against the better of the two, at 17/78 past questions, with intervals over subjects, cases or persons, and
    the change that the cost model predicts with either kind of losses
 3  the scores of the router with a model: in how many pairs a question about the present scores higher than one about the past, and how many questions one turned cut would read rightly
 4  the same two rules on the 78 update questions of LongMemEval with the published answers of gpt-4o (showing both sessions or the newer one alone)
Writes results/router_rules.csv (one line per question, no text), results/router_rows.csv (one line per question and design, for the audits) and results/router.json.
Usage: python3 routers_without_model.py FOLDER_OF_MERGE_ACCOUNTABILITY [FOLDER_OF_RESULTS]      the first is public/merge-accountability of src/fetch_public.py; the files of ValidMem and Memora are fetched"""
import ast
import collections
import contextlib
import csv
import gzip
import io
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RELEASE, SAVE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "out")
os.makedirs(SAVE, exist_ok=True)
os.chdir(ROOT)
COPIES = {"validmem": os.environ.get("VALIDMEM", ""), "memora": os.environ.get("MEMORA", "")}      # files that are there already; else they are fetched
PI, DRAWS = 17 / 78, 20000
rng = np.random.default_rng(20261226)
OUT = {}

# ---------------------------------------------------------------- the two rules
MONTHS = "january february march april may june july august september october november december".split()
ONE = set("was were did had previous previously before former formerly earlier original originally initial initially first".split())
TWO = {("used", "to"), ("last", "time")}


def tokens(text):
    return re.findall(r"[a-z]+|\d+", text.lower())


def names_a_date(text):
    t = tokens(text)
    year = any(w.isdigit() and len(w) == 4 and 1900 <= int(w) <= 2099 for w in t)               # also the year of a date in digits
    month = any((a in MONTHS and b.isdigit()) or (b in MONTHS and a.isdigit()) for a, b in zip(t, t[1:]))
    return year or month


def speaks_of_the_past(text):
    t = tokens(text)
    return names_a_date(text) or bool(ONE & set(t)) or bool(TWO & set(zip(t, t[1:])))


RULES = {"date": names_a_date, "word": speaks_of_the_past}
for text, date, word in (("Where do I live?", 0, 0), ("As of March 1985: Who owns it?", 1, 1), ("What was my goal on 4 June 2025?", 1, 1), ("What was it?", 0, 1), ("May I see it?", 0, 0), ("Where did I live last time?", 0, 1), ("the 7/22 trip", 0, 0)):
    assert (names_a_date(text), speaks_of_the_past(text)) == (bool(date), bool(word)), text

# ---------------------------------------------------------------- texts of the questions
tree = ast.parse(open("src/reading/facts_read.py", encoding="utf-8").read())      # the wording of the questions about facts stands in the program of the run
ASK = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "ASK")
def stored(run, name):
    """a file of a run as it is kept in this package, packed or not"""
    p = os.path.join(ROOT, "results", "reading", "MEM-" + run, name + ".json")
    return json.load(open(p, encoding="utf-8") if os.path.isfile(p) else gzip.open(p + ".gz", "rt", encoding="utf-8"))


TEXT = {}
for run in ("S1", "S4"):
    for q, x in stored(run, "items").items():
        TEXT[q] = ASK[x["rel"]] if x["kind"] == "present" else f"As of {MONTHS[int(x['t'][5:7]) - 1].title()} {int(x['t'][:4])}: {ASK[x['rel']]}"
sys.path.insert(0, os.path.join(ROOT, "src", "reading"))
import loaders as L                                         # noqa: E402
from qtime import sets                                      # noqa: E402

raw = {k: open(p, "rb").read() if os.path.isfile(p) else L.fetch(k, quiet=True) for k, p in COPIES.items()}
assert __import__("hashlib").sha256(raw["validmem"]).hexdigest() == L.SOURCES["validmem"][2]
L.content_hash("memora", raw["memora"])                     # stops if the files inside differ from the recorded ones
TEXT.update({q.qid: q.text for q in sets.validmem_set(L.parse_validmem(json.loads(raw["validmem"]))).Q})
memora = L.parse_memora(raw["memora"], periods=("monthly", "quarterly"))
TEXT.update({q["qid"]: q["text"] for mode in ("asked then", "look back") for q in L.memora_asof_questions(memora, mode)})

# ---------------------------------------------------------------- stored answers and marks of the small check, scores of the router with a model
NAME = {"real histories": "real", "real histories, larger model": "real4b", "ValidMem": "validmem", "Memora": "memora"}
Q = {}                                                      # set -> question -> what the two lists gave
for r in csv.DictReader(open("results/paper/small_check_rows.csv", encoding="utf-8")):
    if r["design"] == "close at once":
        Q.setdefault(r["set"], {})[r["question"]] = {"unit": r["unit"], "kind": r["kind"], "cal": int(r["calibration"]), "all": int(r["right_all"]), "close": int(r["right"]), "cleaned": int(r["cleaned"]), "lost": int(r["lost"])}
score = {}
for run, s in (("S1", "real histories"), ("S4", "real histories, larger model")):
    a = stored(run, "answers")
    score.update({(s, q): float(a[q + "|router"]) for q in Q[s]})
for run, s in (("S2", "ValidMem"), ("S3a", "Memora"), ("S3b", "Memora")):
    score.update({(s, q): float(x["router"]) for q, x in stored(run, "cases")["cases"].items()})
flags, rows = [], []
for s, qs in Q.items():
    for q, x in sorted(qs.items()):
        x.update({k: int(f(TEXT[q])) for k, f in RULES.items()})
        flags.append({"set": s, "question": q, "kind": x["kind"], "calibration": x["cal"], "past_by_date_rule": x["date"], "past_by_word_rule": x["word"], "router_score": round(score[s, q], 3)})
        for d, hide in (("show all notes", 0), ("close at once", 1), ("mark, date rule", 1 - x["date"]), ("mark, word rule", 1 - x["word"])):
            rows.append({"set": s, "question": q, "unit": x["unit"], "kind": x["kind"], "calibration": x["cal"], "design": d, "right_all": x["all"], "right": x["close"] if hide else x["all"], "cleaned": hide * x["cleaned"], "lost": hide * x["lost"]})


def put(name, value, draws=None, **more):
    OUT[name] = {"value": round(float(value), 4), **({} if draws is None else dict(zip(("lo", "hi"), (round(float(v), 4) for v in np.quantile(draws, (.025, .975)))))), **more}


# ---------------------------------------------------------------- 1
for s, qs in Q.items():
    for rule in RULES:
        for kind in ("present", "past", "other"):
            v = [x for x in qs.values() if x["kind"] == kind]
            if v:
                put(f"{NAME[s]}.{rule}.{kind}.as_past", sum(x[rule] for x in v), of=len(v))

# ---------------------------------------------------------------- 2
LOSS = {}
for r in csv.DictReader(open("results/paper/check_losses.csv", encoding="utf-8")):
    LOSS[r["set"].lower(), "own" if r["questions"] == "own" else "other"] = {k: float(r[k] or 0) for k in ("b", "c1", "c", "c0")}
used4 = stored("S4", "result")["stamp"]["losses on dialogues"]
LOSS["real histories, larger model", "other"] = {"b": 100 * used4["b"], "c": 100 * used4["c"], "c1": 0.0, "c0": 0.0}
for s, qs in Q.items():
    v = [x for x in qs.values() if not x["cal"]]            # as in the measured columns of the table: without the questions behind the own losses
    units = sorted({x["unit"] for x in v})
    W = np.vstack([np.ones(len(units)), rng.multinomial(len(units), [1 / len(units)] * len(units), size=DRAWS)]).astype(float)[:, [units.index(x["unit"]) for x in v]]
    is_ = {k: np.array([x["kind"] == k for x in v], float) for k in ("present", "past", "other")}
    lam = is_["other"].sum() / (is_["present"].sum() + is_["past"].sum())
    weight = {"present": 1 - PI, "past": PI, "other": lam}

    def change(right):
        """accuracy against showing all notes per question about a changed pair: row 0 as measured, the others drawn again"""
        g, out = np.array([right(x) - x["all"] for x in v], float), 0
        for k, w in weight.items():
            n = W @ is_[k]
            out = out + w * np.divide(W @ (is_[k] * g), n, out=np.zeros(len(W)), where=n > 0)
        return 100 * out

    G = {"close": change(lambda x: x["close"]), **{rule: change(lambda x, rule=rule: x["all"] if x[rule] else x["close"]) for rule in RULES}}
    put(f"{NAME[s]}.close.meas", G["close"][0], G["close"][1:])
    for rule in RULES:
        put(f"{NAME[s]}.{rule}.meas", G[rule][0], G[rule][1:])
        d = G[rule] - G["close"]
        put(f"{NAME[s]}.{rule}.less.close", d[0], d[1:], **{"share of draws at zero": round(float((d[1:] <= 1e-9).mean()), 4)})
        d = G[rule] - np.maximum(G["close"], 0)
        put(f"{NAME[s]}.{rule}.less.better", d[0], d[1:])
        for which in ("own", "other"):
            if (s.lower(), which) in LOSS:
                c = LOSS[s.lower(), which]
                p = {k: np.mean([(1 - x[rule]) * x[e] for x in v if x["kind"] == w] or [0.0]) for k, w, e in (("p1", "present", "cleaned"), ("p2", "present", "lost"), ("p3", "past", "lost"), ("p4", "other", "lost"))}
                put(f"{NAME[s]}.{rule}.pred.{which}", (1 - PI) * (max(c["b"], 0) * p["p1"] - max(c["c1"], 0) * p["p2"]) - PI * max(c["c"], 0) * p["p3"] - lam * max(c["c0"], 0) * p["p4"], rates={k: round(float(x), 4) for k, x in p.items()})


# ---------------------------------------------------------------- 3
def above(x, y):
    """share of pairs in which a value of x is larger than one of y, ties count half"""
    x, y = np.asarray(x, float)[:, None], np.asarray(y, float)[None]
    return float((x > y).mean() + (x == y).mean() / 2)


for s, qs in Q.items():
    a, b = ([score[s, q] for q, x in qs.items() if x["kind"] == k] for k in ("present", "past"))
    boot = [above(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(4000)]
    put(f"{NAME[s]}.score.above", above(a, b), boot, present=len(a), past=len(b), present_read_as_present=int(sum(x > 0 for x in a)), past_read_as_present=int(sum(x > 0 for x in b)))
    hit = []                                                # the sign turned round: "past" above a cut that comes from the other half of the questions
    for _ in range(500):
        p, q = rng.permutation(a), rng.permutation(b)
        (p1, p2), (q1, q2) = np.array_split(p, 2), np.array_split(q, 2)
        z = max((*p1, *q1), key=lambda z: (p1 <= z).mean() + (q1 > z).mean())
        hit.append(((p2 <= z).mean() + (q2 > z).mean()) / 2)
    put(f"{NAME[s]}.score.turned", np.mean(hit))

# ---------------------------------------------------------------- 4
both, newer = ({r["question_id"]: r for r in map(json.loads, open(f"{RELEASE}/{n}", encoding="utf-8"))} for n in ("answers_store_both.jsonl", "answers_invalidated.jsonl"))
cls = {r["question_id"]: r["class"] for r in csv.DictReader(open(f"{RELEASE}/question_classes.csv", encoding="utf-8"))}
P = []
for q, c in sorted(cls.items()):
    text = both[q]["question"]
    assert text == newer[q]["question"]
    x = {"past": c != "current-value", "show": int(bool(both[q]["correct"])), "hide": int(bool(newer[q]["correct"])), **{k: int(f(text)) for k, f in RULES.items()}}
    x.update({"told": x["show"] if x["past"] else x["hide"], **{"by " + k: x["show"] if x[k] else x["hide"] for k in RULES}})
    P.append(x)
    flags.append({"set": "LongMemEval, updates", "question": q, "kind": "past" if x["past"] else "present", "calibration": 0, "past_by_date_rule": x["date"], "past_by_word_rule": x["word"], "router_score": ""})
n = len(P)
W = np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, size=DRAWS)]).astype(float)
R = {k: W @ np.array([x[k] for x in P], float) for k in ("show", "hide", "told", "by date", "by word")}
for k, v in R.items():
    put(f"gpt4o.{k.replace('by ', '')}.right", v[0], of=n)
for k in RULES:
    for kind, w in (("present", False), ("past", True)):
        put(f"gpt4o.{k}.{kind}.as_past", sum(x[k] for x in P if x["past"] == w), of=sum(x["past"] == w for x in P))
    for other in ("show", "hide"):
        d = 100 * (R["by " + k] - R[other]) / n
        put(f"gpt4o.{k}.less.{other}", d[0], d[1:])
d = 100 * (R["told"] - R["by word"]) / n
put("gpt4o.told.less.word", d[0], d[1:])

for name, x in (("router_rules.csv", flags), ("router_rows.csv", rows)):
    with open(os.path.join(SAVE, name), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(x[0]))
        w.writeheader()
        w.writerows(x)
json.dump(OUT, open(os.path.join(SAVE, "router.json"), "w", encoding="utf-8"), indent=1)
for k, v in OUT.items():
    print(k, v)
