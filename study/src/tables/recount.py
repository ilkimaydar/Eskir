"""Counts the main numbers of our experiments again, from the stored rows and from the files that other authors published, with code that shares nothing with the
programs that made them. Prints one line per number: PASS if it equals the printed value to its last printed digit (intervals: within the tolerance that is
given, because they come from random draws), otherwise FAIL.
Usage: python3 recount.py [--public FOLDER] [--draws 2000]
--public: the folder that fetch_public.py has filled (answers of gpt-4o, StaleBench); without it the numbers that need these files are left out."""
import argparse
import collections
import csv
import gzip
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
REL = {"P39": "position held", "P54": "sports team", "P108": "employer", "P69": "school", "P127": "owner", "P102": "party", "P286": "head coach", "P488": "chair",
       "P6": "head of government", "P35": "head of state"}
LISTED = ("P127", "P69", "P35", "P6", "P488", "P102", "P286")          # the seven relations that a cautious list closes
rows = []


def add(key, value, what, tol=0.0):
    rows.append((key, float(value), what, tol))


def js(*p):
    return json.load(open(os.path.join(RES, *p), encoding="utf-8"))


def day_of_the_change(draws, rng):
    """share of older facts that still hold when the next one begins; one row per subject in subjects.npz"""
    for run, rel in (("MEM-35", [r for r in REL if r != "P35"]), ("MEM-41", ["P35"])):
        z = np.load(os.path.join(RES, "facts", run, "subjects.npz"))
        c = {str(n): i for i, n in enumerate(z["cols"])}
        for r in rel:
            a = z[r].astype(float)
            t = a.sum(0)
            add(f"kw.day.{REL[r].replace(' ', '_')}", 100 * t[c["still"]] / t[c["known"]], f"percent of older facts that still hold on the day of the change, {REL[r]}")
            if r in ("P39", "P54", "P108"):
                w = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=draws)
                q = np.percentile(100 * (w @ a[:, c["still"]]) / (w @ a[:, c["known"]]), [2.5, 97.5])
                for e, v in zip(("lo", "hi"), q):
                    add(f"kw.day.{REL[r].replace(' ', '_')}.{e}", v, f"end of its 95 percent interval ({e})", 0.35)


def questions(draws, rng):
    """what closing every older fact does to dated questions; one row per question"""
    S = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros(6)))
    n = collections.Counter()
    with gzip.open(os.path.join(RES, "facts", "MEM-38b", "questions.tsv.gz"), "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            hidden, shown_before, still_shown = int(r["own_rank_rel"]) < 99, int(r["outdated_rank_rel"]) > 0, int(r["outdated_rank_rel"]) == 99
            none_left = r["C_right"] == "0"
            freed = shown_before and not still_shown
            S[r["relation"]][r["subject"]] += (1, hidden, freed and not hidden, none_left, freed and not none_left, still_shown)
            n["all"] += 1
            n["lost"] += hidden
            n["outdated"] += still_shown
            if r["relation"] in LISTED:
                n["listed lost"] += hidden
                n["listed outdated"] += still_shown
            else:
                n["other shown before"] += shown_before
    add("kw.questions", n["all"], "dated questions about Wikidata")
    add("kw.subjects", len({s for v in S.values() for s in v}), "subjects behind them")
    add("q.all.outdated", 100 * n["outdated"] / n["all"], "percent of questions that still see an outdated fact if every older fact is closed")
    add("q.all.lost", 100 * n["lost"] / n["all"], "percent of questions whose own fact is hidden then")
    add("q.safe.outdated", 100 * (n["listed outdated"] + n["other shown before"]) / n["all"], "the same if only the seven listed relations are closed: outdated fact in view")
    add("q.safe.lost", 100 * n["listed lost"] / n["all"], "the same: own fact hidden")
    need = {}
    for r, by in S.items():
        a = np.array(list(by.values()))
        t = a.sum(0)
        k = REL[r].replace(" ", "_")
        need[r] = 100 * t[1] / (t[1] + t[2])
        add(f"kw.need.{k}", need[r], f"percent of the touched questions that need exactly the old fact, {REL[r]}")
        add(f"kw.any.{k}", 100 * t[3] / (t[3] + t[4]), f"the same if any value that holds will do, {REL[r]}")
        if r == "P39":
            w = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=draws) @ a
            for e, v in zip(("lo", "hi"), np.percentile(100 * w[:, 1] / (w[:, 1] + w[:, 2]), [2.5, 97.5])):
                add(f"kw.need.{k}.{e}", v, f"end of its 95 percent interval ({e})", 0.35)


def published(rng):
    """error of the cost model on the fourteen memories of StaleBench, from the stored cells"""
    T = [r for r in csv.DictReader(open(os.path.join(RES, "published", "PUB2", "published_account.csv"), encoding="utf-8")) if r["group"] == "tested"]
    for key, nam in (("short", "short forms"), ("full", "full names")):
        c = [r for r in T if r["naming"] == nam]
        add(f"pub2.{key}.error", np.mean([abs(float(r["measured"]) - float(r["predicted (A)"])) for r in c]), f"mean error of the cost model in points, {nam}, {len(c)} memories")
        add(f"pub2.{key}.nothing", np.mean([abs(float(r["measured"])) for r in c]), f"mean error of assuming constant accuracy, {nam}")
    c = [r for r in T if r["naming"] == "short forms" and " | " in r["design"]]
    add("pub2.sys.error", np.mean([abs(float(r["measured"]) - float(r["predicted (A)"])) for r in c]), f"the same for the {len(c)} rows of real systems, short forms")
    add("pub2.sys.nothing", np.mean([abs(float(r["measured"])) for r in c]), "constant accuracy, real systems")
    P = js("published", "PUB3", "published_validmem.json")
    for key, f in (("error", "account"), ("nothing", "nothing changes"), ("chance", "chance")):
        add(f"pub3.{key}", np.mean([P["account"][m][k][f] for m in P["account"] for k in ("now", "past")]), f"ValidMem, ten published models, mean error in points: {f}")


def answers_of_gpt4o(folder, rng):
    """losses, threshold, limit and regret from the answers that Izgorodin and Timoshina published"""
    d = os.path.join(folder, "merge-accountability")
    ok = {}
    for k in ("store_both", "invalidated"):
        with open(os.path.join(d, f"answers_{k}.jsonl"), encoding="utf-8") as f:
            ok[k] = {r["question_id"]: float(bool(r["correct"])) for r in map(json.loads, f)}
    cls = {r["question_id"]: r["class"] for r in csv.DictReader(open(os.path.join(d, "question_classes.csv"), encoding="utf-8"))}
    now, past = [q for q in cls if cls[q] == "current-value"], [q for q in cls if cls[q] == "lookback"]
    b = np.mean([ok["invalidated"][q] - ok["store_both"][q] for q in now])
    c = np.mean([ok["store_both"][q] - ok["invalidated"][q] for q in past])
    pi = len(past) / len(cls)
    add("cost.4o.b", 100 * b, "points that an outdated session costs gpt-4o, 61 present questions")
    add("pub.gpt4o.peak.one", 100 * b / (b + c), "threshold b / (b + c) in percent, gpt-4o, whole sessions")
    add("pub.gpt4o.fact.border", 100 * (b / (b + c) - pi) / (1 - pi), "limit at 17 past questions in 78, percent")
    U = np.array([(ok["store_both"][q], ok["invalidated"][q]) for q in now])
    V = np.array([(ok["store_both"][q], ok["invalidated"][q]) for q in past if not q.endswith("_abs")])
    g, tot = np.arange(21) / 20, np.zeros(3)
    n = 4000
    for _ in range(n):
        i, j = rng.permutation(len(U)), rng.permutation(len(V))
        for a, z in ((0, 1), (1, 0)):
            u1, u2, v1, v2 = U[i[a::2]], U[i[z::2]], V[j[a::2]], V[j[z::2]]
            lb, lc = max(0, (u1[:, 1] - u1[:, 0]).mean()), max(0, (v1[:, 0] - v1[:, 1]).mean())
            show = (1 - g) * u2[:, 0].mean() + g * v2[:, 0].mean()
            close = (1 - g) * u2[:, 1].mean() + g * v2[:, 1].mean()
            pick = np.where((1 - g) * lb > g * lc, close, show)
            best = np.maximum(show, close)
            tot += [(best - x).mean() for x in (pick, show, close)]
    for k, v in zip(("chosen", "show", "close"), 100 * tot / (2 * n)):
        add(f"choice.4o.all.{k}", v, f"mean regret in points over 21 mixes, {k}", 0.2)


MIX, STEPS = 17 / 78, [i / 20 for i in range(21)]                      # share of questions about the past in the study; the 21 shares of the regret
TURN = {"now": 0, "past": 1, "other": 2}


def histories(run):
    """one run on the real histories: its questions in the form of own_questions, and the losses that were used"""
    r = js("reading", run, "result.json")
    by = {}
    with open(os.path.join(RES, "reading", run, "rows.tsv"), encoding="utf-8") as f:
        for x in csv.DictReader(f, delimiter="\t"):
            if x["half"] == "B":
                d = {"all notes": "show", "every older note closed by rule": "old notes gone", "by rule, for present questions only": "labels", "strict list by rule": "strict"}.get(x["design"], x["design"][0])
                by.setdefault(x["id"], (x["id"], "now" if x["kind"] == "present" else x["kind"], x["id"].split("|")[1], False, {}))[4][d] = (x["grade"] in ("right", "both"), x["effect"])
    base = r["losses on half A"]["b"]["right with all notes"]
    o, w = r["stamp"]["losses on dialogues"], r["stamp"]["losses of half A"]
    return list(by.values()), {"other": (o["b"], o["c"], base, 0.0), "own": (w["b"], w["c"], base, 0.0)}


def own_questions():
    """every question that our own model has read: set -> list of (id, kind, person or case, behind the own losses, {design: (right, state)}), and the losses that were used"""
    Q, L = {}, {}
    Q["real"], L["real"] = histories("MEM-S1")
    for name, runs in (("vm", ("MEM-S2",)), ("me", ("MEM-S3a", "MEM-S3b"))):
        Q[name], own = [], []
        for run in runs:
            c, r = js("reading", run, "cases.json"), js("reading", run, "result.json")
            for i, x in c["cases"].items():
                if x["right"]:
                    d = {("show" if n[0] == "P" else "old notes gone" if n.startswith("L close") else "labels" if n[0] == "L" else n[0]): (x["right"][j] == "1", {"f": "freed", "h": "hidden", "s": "same"}[x["effect"][j]]) for j, n in enumerate(c["designs"])}
                    Q[name].append((i, x["kind"], x["cluster"], x["calibration"], d))
            z = r["stamps"][0]["losses"]
            L[name] = {"other": (z["b"], z["c"], z["c1"], z["c0"])}
            own.append(r["stamps"][1]["losses"])
        part = lambda k, t: sum(z[k] * z["from"][t] for z in own) / max(1, sum(z["from"][t] for z in own))      # noqa: B023,E731
        L[name]["own"] = (part("b", "now"), part("c", "past"), part("c1", "now"), part("c0", "other"))
    return Q, L


def own_designs(rng, draws):
    """the six designs with our own model on the three held-back sets: counts, changes, error of the cost model, regret"""
    Q, L = own_questions()
    printed = {"real": "real", "vm": "validmem", "me": "memora"}
    for s, v in Q.items():
        for k in TURN:
            if any(q[1] == k for q in v):
                add(f"read.{printed[s]}.{k}", sum(q[1] == k for q in v), f"questions read, {printed[s]}, {k}")
        add(f"read.{printed[s]}", len(v), f"questions read, {printed[s]}")
    add("read.all", sum(map(len, Q.values())), "questions read on the three held-back sets")
    pairs = [0, 0]
    half = set(js("reading", "MEM-S1", "result.json")["stamp"]["questions"])
    for k, x in js("reading", "MEM-S1", "answers.json").items():
        if k.split("|")[4] in ("arrive", "ask") and "|".join(k.split("|")[:4]) in half:
            pairs[0] += x > 0
            pairs[1] += 1
    for run in ("MEM-S2", "MEM-S3a", "MEM-S3b"):
        for x in js("reading", run, "cases.json")["cases"].values():
            v = [float(p) for when in ("arrive", "ask") for _, y in x["each"][when] for _, p in y]
            v = [p for p in v if np.isfinite(p)]
            pairs[0] += sum(p > 0 for p in v)
            pairs[1] += len(v)
    add("yes.n", pairs[0], "pairs of notes in which the small model calls the older one outdated")
    add("yes.of", pairs[1], "pairs of notes that it was asked about")

    def change(v, d, k, w=None):
        """mean change in accuracy of design d against showing all notes, questions of kind k"""
        w = w or collections.defaultdict(lambda: 1)
        a = [((q[4][d][0] - q[4]["show"][0]), w[q[2]]) for q in v if q[1] == k]
        n = sum(y for _, y in a)
        return sum(x * y for x, y in a) / n if n else 0.0

    def told(v, d, k, w=None):
        return 0.0 if k == "past" else change(v, d, k, w)                 # the memory is told which questions look back

    def mixed(f, v, d, p, w=None):
        n = collections.Counter(q[1] for q in v)
        return (1 - p) * f(v, d, "now", w) + p * f(v, d, "past", w) + n["other"] / max(1, n["now"] + n["past"]) * f(v, d, "other", w)

    def foretold(v, d, k, loss):
        a = [q[4][d][1] for q in v if q[1] == k]
        if not a:
            return 0.0
        b, c, c1, c0 = loss
        return (b * a.count("freed") / len(a) if k == "now" else 0) - {"now": c1, "past": c, "other": c0}[k] * a.count("hidden") / len(a)
    rest = {s: [q for q in v if not q[3]] for s, v in Q.items()}          # without the questions behind the own losses
    for s, v in rest.items():
        for d, name in (("A", "Close at once"), ("B", "Mark and route"), ("C", "Test when asked"), ("D", "Test and route")):
            add(f"table.{name.lower().replace(' ', '_')}.{s}", 100 * mixed(change, v, d, MIX), "change in points at 22 percent of past questions")
    v = rest["real"]
    add("main.real.q17.close.meas", 100 * mixed(change, v, "A", MIX), "real histories, closing at once, points")
    add("main.real.q17.marktold.meas", 100 * mixed(told, v, "A", MIX), "real histories, a memory that is told which questions concern the past")
    add("h4.real.q17.waitingtold", 100 * (mixed(told, v, "A", MIX) - max(0.0, mixed(change, v, "A", MIX))), "value of waiting with a router without errors")
    add("hist.q17.b", 100 * change(v, "A", "now"), "real histories: loss next to outdated notes, points")
    who, B = sorted({q[2] for q in v}), []
    for _ in range(draws):
        w = collections.Counter(who[i] for i in rng.integers(0, len(who), len(who)))
        B.append(100 * (mixed(told, v, "A", MIX, w) - max(0.0, mixed(change, v, "A", MIX, w))))
    for e, x in zip(("lo", "hi"), np.percentile(B, [2.5, 97.5])):
        add(f"h4.real.q17.waitingtold.{e}", x, f"end of its 95 percent interval ({e})", 0.6)
    v, loss = histories("MEM-S4")                                        # the larger model on some questions of the same histories
    for k, m in (("now", sum(q[1] == "now" for q in v)), ("past", sum(q[1] == "past" for q in v)), ("n", len(v))):
        add(f"s4.{k}", m, f"questions that the larger model has read ({k})")

    def larger(w=None):
        """closing at once; marking and routing, and closing with a router without errors, each against the better of closing and showing all notes"""
        x = mixed(change, v, "A", MIX, w)
        return x, mixed(change, v, "B", MIX, w) - max(0.0, x), mixed(told, v, "A", MIX, w) - max(0.0, x)
    who = sorted({q[2] for q in v})
    B = [larger(collections.Counter(who[i] for i in rng.integers(0, len(who), len(who)))) for _ in range(draws)]
    for key, x, ends in zip(("main.real4b.q4b.close.meas", "s4.waiting", "s4.told"), larger(), 100 * np.percentile(B, [2.5, 97.5], axis=0).T):
        add(key, 100 * x, "larger model: " + {"m": "closing at once", "w": "value of waiting", "t": "the same with a router without errors"}[key.removeprefix("s4.")[0]] + ", points")
        for e, y in zip(("lo", "hi"), ends):
            add(f"{key}.{e}", y, f"end of its 95 percent interval ({e})", 0.9)
    for d, name in (("B", "mark"), ("C", "ask"), ("D", "askroute")):
        add(f"main.real4b.q4b.{name}.meas", 100 * mixed(change, v, d, MIX), "larger model: the same list as closing at once, points")
    cells = [(change(v, d, k), foretold(v, d, k, loss["other"])) for d in "AEBFCD" for k in ("now", "past")]
    add("s4.error", 100 * np.mean([abs(x - y) for x, y in cells]), f"larger model: mean error of the cost model over {len(cells)} cells")
    add("s4.nothing", 100 * np.mean([abs(x) for x, _ in cells]), "larger model: the same for constant accuracy")
    for which, P in (("other", Q), ("own", rest)):
        err, none = [], []
        for s, v in P.items():
            for d in "AEBFCD":
                if d in v[0][4]:
                    for k in TURN:
                        if any(q[1] == k for q in v):
                            m = change(v, d, k)
                            err.append(100 * abs(m - foretold(v, d, k, L[s][which])))
                            none.append(100 * abs(m))
        add(f"h2.{which}.error", np.mean(err), f"mean error of the cost model over {len(err)} cells, losses: {which}")
        add(f"h2.{which}.nothing", np.mean(none), "the same for constant accuracy")
    regret = collections.defaultdict(list)
    for s, v in rest.items():
        D = ["show", *[d for d in "AEBFCD" if d in v[0][4]]]
        gain = {(d, p): mixed(change, v, d, p) for d in D for p in STEPS}
        best = {p: max(gain[d, p] for d in D) for p in STEPS}
        for which, key in (("other", "h3.chosenother.all"), ("own", "h3.chosen.all")):
            pick = {p: max(D, key=lambda d: (round(mixed(lambda v, d, k, w: foretold(v, d, k, L[s][which]), v, d, p), 12), -D.index(d))) for p in STEPS}      # noqa: B023
            regret[key].append(np.mean([best[p] - gain[pick[p], p] for p in STEPS]))
        regret["h3.show.all"].append(np.mean([best[p] - gain["show", p] for p in STEPS]))
        regret["h3.close.all"].append(np.mean([best[p] - gain["A", p] for p in STEPS]))
    for k, x in regret.items():
        add(k, 100 * np.mean(x), "mean regret in points over 21 shares and three sets")


def small_model(rng):
    """threshold of the small model and the reading by hand"""
    R = {f: {(r["set"], r["question"], r["list"]): r["grade"] for r in csv.DictReader(open(os.path.join(RES, "losses", f"answers_qwen3-1.7b{f}.csv"), encoding="utf-8"))} for f in ("", "_first_reading")}
    A, gone = R[""], set(js("losses", "losses_qwen3-1.7b.json")["losses"]["c"]["left out, the old value grows with the calendar"])

    def loss(s, one, two):
        ids = {q for x, q, _ in A if x == s} - (gone if s.endswith("past") else set())
        return np.mean([(A[s, q, one] == "right") - (A[s, q, two] == "right") for q in ids if (s, q, one) in A and (s, q, two) in A])
    b, c = (loss("LongMemEval", "needed", "both") + loss("BEAM", "needed", "both")) / 2, loss("LongMemEval, past", "both", "outdated")
    add("cost.q17.b", 100 * b, "what an outdated note costs Qwen3-1.7B, points")
    add("q17.threshold", 100 * b / (b + c), "its threshold b / (b + c), percent")
    add("q17.limit", 100 * (b / (b + c) - MIX) / (1 - MIX), "largest share of old facts that still hold, percent")
    add("q17.reread", len(R["_first_reading"]), "answers read again with more tokens")
    add("q17.reread.changed", sum(g != A[k] for k, g in R["_first_reading"].items()), "of these with another mark")
    for f, key in (("dialogues", "dev"), ("ValidMem", "vm"), ("Memora", "me")):
        lab = dict(x.split("\t")[:2] for x in open(os.path.join(RES, "reading", "by_hand", f, "labels.tsv"), encoding="utf-8").read().splitlines() if x)
        drawn = js("reading", "by_hand", f, "key.json")["drawn"]
        add(f"hand.{key}.n", len(drawn), f"answers read by hand, {f}")
        add(f"hand.{key}.same", sum((lab[str(i)] == "R") == (x["mark"] == "right") for i, x in enumerate(drawn, 1) if lab[str(i)] != "U"), "of these with the verdict of the value match")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--public")
    a.add_argument("--draws", type=int, default=2000)
    a = a.parse_args()
    rng = np.random.default_rng(7)                                       # another start than in the programs of our experiments
    day_of_the_change(a.draws, rng)
    questions(a.draws, rng)
    published(rng)
    small_model(rng)
    own_designs(rng, a.draws)
    if a.public:
        answers_of_gpt4o(a.public, rng)
    P = {r["key"]: r for r in csv.DictReader(open(os.path.join(RES, "paper", "printed_numbers.csv"), encoding="utf-8"))}
    T = os.path.join(RES, "paper", "main_table.csv")
    if os.path.isfile(T):                                                # the table of the article, one row per design
        for r in csv.DictReader(open(T, encoding="utf-8")):
            for s in ("real", "vm", "me"):
                if re.fullmatch(r"-?[\d.]+", r[f"{s}_meas"]):
                    P[f"table.{r['design'].lower().replace(' ', '_')}.{s}"] = {"printed": f"{float(r[f'{s}_meas']):.1f}", "digits": 1}
    bad = left = 0
    for key, v, what, tol in rows:
        if key not in P:
            left += 1
            print(f"{'not printed':11s} {key:32s} {v:10.3f}  {what}")
            continue
        p, digits = float(P[key]["printed"].replace(",", "")), int(P[key]["digits"])
        good = abs(v - p) <= 0.5000001 * 10 ** -digits + tol
        bad += not good
        print(f"{'PASS' if good else 'FAIL':11s} {key:32s} {v:10.3f}  printed {P[key]['printed']:>8s}  {what}")
    print(f"{len(rows) - bad - left} PASS, {bad} FAIL, {left} kept in the list but not used on the front page")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
