#!/usr/bin/env python3
"""The numbers of the manuscript that rest on the counts made after the runs (keys upg.*, ref.* and pick.*), taken from their result files, in the form of
results/paper/printed_numbers.csv: key, printed value, digits, scale, unit, state, file, how. Nothing is counted anew; the checks in the code hold the
statements that go with a number (for example "in none of the six cases"). No model runs.
Usage: python3 -B later_numbers.py FOLDER NEW_FOLDER      FOLDER holds upg.json, upg_test_kinds.json, ref2.json and pick.json (stored copies: results/paper);
writes NEW_FOLDER/printed_numbers_later.csv (stored copy: results/paper)"""
import csv
import json
import os
import sys

STUDY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.path.join(STUDY, "results", "paper")
SOURCE, DEST = sys.argv[1], sys.argv[2]
MODELS, SETS = ("q8b", "phi4"), ("real", "validmem", "memora")
ROWS = {}


def load(name, folder=SOURCE):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)


def add(key, value, digits, unit, name, how, lo=None, hi=None):
    for k, v, h in ((key, value, how), (f"{key}.lo", lo, "end of the 95 percent interval"), (f"{key}.hi", hi, "end of the 95 percent interval")):
        if v is not None:
            ROWS[k] = {"key": k, "printed": f"{v:.{digits}f}", "digits": digits, "scale": 1, "unit": unit, "state": "final", "file": f"results/paper/{name}", "how": h}


d, t, r, pk = load("upg.json"), load("upg_test_kinds.json"), load("ref2.json"), load("pick.json")
large = load("large.json", PAPER)
with open(os.path.join(PAPER, "printed_numbers.csv"), encoding="utf-8") as f:
    OLD = {x["key"]: float(x["printed"].replace(",", "")) for x in csv.DictReader(f) if x["key"].startswith("large.") and x["key"].count(".") < 3}

# ---------------------------------------------------------------- the counts of plans/PLAN_UPG_MEM.md
U, TJ = "upg.json", "upg_test_kinds.json"
v = [100 * x["share"] for k, x in t.items() if k.endswith(".outdated")]
add("upg.test.outdated.lo", min(v), 0, "percent", TJ, "least share of outdated notes marked over two models, two sets, two moments")
add("upg.test.outdated.hi", max(v), 0, "percent", TJ, "largest share of the same")
for moment in ("arrive", "ask"):
    v = [100 * x["share"] for k, x in t.items() if k.endswith(f".{moment}.current")]
    add(f"upg.test.current.{moment}.hi", max(v), 0, "percent", TJ, f"largest share of current needed notes marked by mistake, test at {moment}, two models, two sets")
R = d["components"]["router"]
add("upg.router.q8b.real.r2", 100 * R["q8b.real.with the day"]["r2_share"], 0, "percent", U, "past questions of the real histories that Qwen3-8B as router reads as present")
add("upg.router.phi4.real.r1", 100 * R["phi4.real.with the day"]["r1_share"], 0, "percent", U, "present questions of the real histories that phi-4 as router reads as past")
assert all(x["r1_share"] == 0 for k, x in R.items() if k.endswith("date rule")) and all(x["r2_share"] == 0 for k, x in R.items() if k.endswith("date rule") and "validmem" not in k)
assert len(d["components"]["condition"]) == 12 and not d["components"]["condition_against"] and all(x["gain"] >= 0 for x in d["components"]["condition"])
M = d["multiplicity"]
for k, key in (("F1", "date"), ("F3", "print")):
    add(f"upg.holm.{key}", M[k]["survive holm, above"], 0, "cases", U, f"of six cases, above zero after Holm: {M[k]['name']}")
add("upg.up.labels", M["F6"]["largest upper end"], 0, "points", U, "largest upper end of the interval, hiding by labels minus showing all, six cases")
assert M["F6"]["interval above zero"] == 0 and M["F4"]["interval above zero"] == 0
P = d["budget"]["primary"]
x = P["diff_equal_answers"]["96"]
add("upg.budget.n96.answers", P["n"]["96"]["answers_cost"], 0, "answers", U, "reading-model answers that choice by the cost model uses with 96 questions")
add("upg.budget.n96.diff", x["value"], 2, "points", U, "regret of choice by the cost model minus choice by sample accuracy at an equal number of answers", lo=x["ci"][0], hi=x["ci"][1])
add("upg.budget.n96.cost", P["n"]["96"]["cost"], 2, "points", U, "regret of choice by the cost model, 96 questions")
add("upg.budget.show", P["n"]["96"]["show"], 2, "points", U, "regret of always showing all notes against the best of the seven designs, same splits")
assert P["verdict"] == "no clear difference" == d["budget"]["paper_pool"]["verdict"]
A = {a["component"]: a for a in d["ablation"]}
for key, name in (("date", "router: date rule"), ("model", "router: model")):
    add(f"upg.abl.{key}", A[name]["value"], 1, "points", U, "mark and route minus close at once, mean over six cases")
v = [-A[k]["value"] for k in ("test at the question, no router", "test at the question, date rule", "test at the question, model as router")]
add("upg.abl.ask.lo", min(v), 0, "points", U, "least mean loss from testing when asked instead of on arrival, three routers")
add("upg.abl.ask.hi", max(v), 0, "points", U, "largest mean loss from testing when asked instead of on arrival, three routers")
add("upg.cost.limit", min(d["cost"][m]["notes_per_question_at_which_asking_is_cheaper"] for m in MODELS), 0, "notes", U, "stored notes per question below which testing on arrival is cheaper, the smaller of two models")
T = d["transfer"]
add("upg.transfer.dev.max", max(T[f"{m}.{s}.development"]["error"] / T[f"{m}.{s}.development"]["nothing"] for m in MODELS for s in SETS), 2, "ratio", U,
    "largest error over error of no change with losses of the development sets, six cases")
x = T["q8b.real.own of memora"]
add("upg.transfer.other.max", x["error"] / x["nothing"], 2, "ratio", U, "the same with the losses of Memora on the real histories, Qwen3-8B, the largest")
assert max(z["error"] / z["nothing"] for z in T.values()) == x["error"] / x["nothing"]

# ---------------------------------------------------------------- the counts of plans/PLAN_REF2_MEM.md
J = "ref2.json"
R1 = r["R1"]
add("ref.compared", sum(r["R4"]["compared"].values()), 0, "questions", J, "questions that compare the designs, calibration ones left out")
# past questions read: every question of the real histories and of Memora, and the "As of" questions of ValidMem, were written or derived by the study
ours = sum(R1[k]["n"] for s in SETS for k in (f"q8b.{s}.study.compared", f"q8b.{s}.study.losses") if k in R1)
theirs = R1["q8b.validmem.authors.all"]["n"]
assert ours + theirs == OLD["large.past.n"]
add("ref.past.ours", ours, 0, "questions", J, "past questions written or derived by the study among those read")
add("ref.vm.authors", theirs, 0, "questions", J, "past questions of ValidMem that its authors wrote")
add("ref.vm.authors.losses", R1["q8b.validmem.authors.losses"]["n"], 0, "questions", J, "of these, the ones behind the own losses")
for m in MODELS:
    x = R1[f"{m}.validmem.authors.all"]
    assert x["date rule takes for past"] == 0 and x["right"]["B|date rule"] == x["right"]["A"]
    add(f"ref.vm.{m}.model", x["right"]["B|with the day"], 0, "questions", J, "right answers on the authors' past questions, mark and route with the model")
    add(f"ref.vm.{m}.close", x["right"]["A"], 0, "questions", J, "the same, close at once (and marks with the date rule)")
assert R1["q8b.validmem.authors.all"]["right"]["P"] == R1["phi4.validmem.authors.all"]["right"]["P"]
add("ref.vm.show", R1["q8b.validmem.authors.all"]["right"]["P"], 0, "questions", J, "right answers on the authors' past questions with all notes shown, each model")
for m in MODELS:
    x = r["R4"][f"b by labels, memora present, compared, {m}"]
    assert x["interval"][0] <= 0 <= x["interval"][1]                                       # "not clearly"
    add(f"ref.setb.{m}", x["points"], 0, "points", J, "right answers to the compared present questions of Memora, outdated notes hidden by labels minus all notes")
F = r["R2"]
assert F["close - show"]["holm below"] == F["close - show"]["interval below zero"] == OLD["large.show.clear"]
assert F["marks date rule - show"]["holm below"] == 0 and F["printed - show"]["holm above"] == M["F3"]["survive holm, above"]
assert F["printed - show"]["interval above zero"] == OLD["large.print.clear"] and F["printed - marks date rule"]["interval above zero"] == OLD["large.printrule.clear"]
assert F["mean gain over show all"]["G"]["mean over six cases"] == max(v["mean over six cases"] for v in F["mean gain over show all"].values())       # "printed marks are ahead on average"
add("ref.below.model", F["marks model - show"]["interval below zero"], 0, "cases", J, "pairs in which marks with the model as router are clearly below showing all")
add("ref.below.model.holm", F["marks model - show"]["holm below"], 0, "cases", J, "the same after Holm's correction")
add("ref.below.date", F["marks date rule - show"]["interval below zero"], 0, "cases", J, "pairs in which marks with the date rule are clearly below showing all")
add("ref.printrule.holm", F["printed - marks date rule"]["holm above"], 0, "cases", J, "pairs in which printed marks beat marks with the date rule after Holm's correction")
add("ref.cond.most", max(r["R4"]["router condition, least share of past questions, percent"]), 0, "percent", J, "largest least share of past questions that the router condition asks for in its twelve cells")
assert all(15 <= r["R4"][f"marked, {m}.memora.arrive.unrelated"] <= 25 for m in MODELS)                      # "about a fifth"
x, y = r["R3"]["other sets.now.arrival"], r["R3"]["own.now.arrival"]
assert x["ratio"] > 1 and y["ratio"] < 1
add("ref.arrive.move", x["measured"], 1, "points", J, "mean size of the measured change on present questions under designs that act on arrival")
add("ref.arrive.move.own", y["measured"], 1, "points", J, "the same size over the questions not behind the own losses")
add("ref.arrive.ratio", x["ratio"], 1, "ratio", J, "error of the cost model over error of no change there, losses of the development sets")
add("ref.arrive.ratio.own", y["ratio"], 2, "ratio", J, "the same with own losses")
assert all(r["R3"][f"{w}.{k}.{mo}"]["ratio"] < 0.6 for w in ("other sets", "own") for k, mo in (("now", "question"), ("past", "arrival"), ("past", "question")))
c = r["R7"]
add("ref.ceiling.other", max(c[f"{m}.{s}"]["ceiling"] for m in MODELS for s in ("real", "validmem")), 1, "points", J, "largest (1 - pi) s on the real histories and ValidMem")
add("ref.ceiling.memora", max(c[f"{m}.memora"]["ceiling"] for m in MODELS), 0, "points", J, "largest (1 - pi) s on Memora")
S = r["R6"]
assert S["verdict"] == "cheaper"
add("ref.equal.lists", S["distinct retrieval measures per fact, mean (lower bound of distinct lists)"], 0, "lists", J, "mean number of different retrieval measures per fact over the 45 ways, a lower bound of the distinct lists")
x = S["n"]["48"]
add("ref.equal.n", 48, 0, "facts", J, "calibration facts of the cost model in the equal-answers reading that is printed")
add("ref.equal.cost", x["cost model"], 1, "points", J, "regret of choice by the cost model with 48 facts")
add("ref.equal.acc", x["measured accuracy"], 1, "points", J, "regret of choice by measured accuracy with the same number of answers")
add("ref.lists.ours", int(round(P["n"]["96"]["answers_sample"] / 96)), 0, "lists", U, "answers that choice by sample accuracy needs per question, seven designs, 96 questions, rounded")

# ---------------------------------------------------------------- choice by accuracy on a calibration sample (pick.py)
K = "pick.json"
for key, name in (("rule", "rule.plain"), ("own", "account.own"), ("other", "account.other sets"), ("show", "show all"), ("close", "close at once")):
    add(f"pick.{key}", pk["regret, mean over four cases and 21 shares"][name], 0 if key == "close" else 2, "points", K, "regret, mean over 21 shares of past questions, ValidMem and Memora, both models")
for key, case, design in (("q8b", "q8b.memora", "G"), ("phi4", "phi4.memora", "G"), ("word", "q8b.validmem", "Bw")):
    x = pk["cases"][case]["more"]
    assert x["picked at 17/78"] == design
    add(f"pick.{key}.gain", x["gain at 17/78"], 1 if key == "word" else 0, "points", K, "the design that the sample picks minus showing all notes at 17/78 past questions", lo=x["lo"], hi=x["hi"])
assert all(pk["cases"][c_]["plain"]["picked at 17/78"] == "P" for c_ in pk["cases"]) and pk["cases"]["phi4.validmem"]["more"]["picked at 17/78"] == "P"
assert all(v["interval"][0] <= 0 <= v["interval"][1] for k, v in ((k, v.get("b on the questions of the set")) for k, v in large["losses"].items()) if v)      # "none clearly"

os.makedirs(DEST, exist_ok=True)
with open(os.path.join(DEST, "printed_numbers_later.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, ["key", "printed", "digits", "scale", "unit", "state", "file", "how"])
    w.writeheader()
    w.writerows(ROWS[k] for k in sorted(ROWS))
print(len(ROWS), "numbers")
