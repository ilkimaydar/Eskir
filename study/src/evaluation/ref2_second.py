"""Second count of the printed values of ref2.json, with its own loader (no eval_51, no eval_cpu) and its own random draws.
Usage: python3 -B ref2_second.py FOLDER STALEBENCH      reads FOLDER/ref2.json, writes FOLDER/ref2_second.json and prints every comparison; exit code 1 on a difference"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "reading", "MEM-51")
DEST, REPO = sys.argv[1], sys.argv[2]
PI = 17 / 78
MODEL = {"q8b": "qwen3-8b", "phi4": "phi-4"}
SET = {"real": "histories", "validmem": "validmem", "memora": "memora"}
PLAIN = {"P show all": "P", "L close, by labels": "L2", "L wait, by labels": "L1"}


def load(m, s):
    folder = f"{RUN}/{MODEL[m]}_{SET[s]}"
    T = {}
    if s == "real":
        for r in csv.DictReader(open(f"{folder}/rows.tsv", encoding="utf-8"), delimiter="\t"):
            if r["half"] != "B":
                continue
            q = T.setdefault(r["id"], {"kind": "now" if r["kind"] == "present" else r["kind"], "unit": r["id"].split("|")[1], "cal": False, "made": True, "right": {}, "eff": {}})
            name = r["design"]
            d = {"all notes": "P", "by rule, for present questions only": "L1", "every older note closed by rule": "L2"}.get(name, name.split(" ")[0])
            q["right"][d] = 1 if r["grade"] in ("right", "both") else 0
            q["eff"][d] = r["effect"][0]                       # s(ame), f(reed), h(idden)
    else:
        C = json.load(open(f"{folder}/cases.json", encoding="utf-8"))
        names = [PLAIN.get(n, n.split(" ")[0]) for n in C["designs"]]
        for qid, x in C["cases"].items():
            if x["right"]:
                T[qid] = {"kind": x["kind"], "unit": x["cluster"], "cal": x["calibration"], "made": bool(x["made"]) or s != "validmem",
                          "right": {d: int(v) for d, v in zip(names, x["right"])}, "eff": dict(zip(names, x["effect"]))}
    routers = json.load(open(f"{folder}/routers.json", encoding="utf-8"))
    printed = json.load(open(f"{folder}/printed.json", encoding="utf-8"))
    for qid, q in T.items():
        now = {"model": routers[qid]["with the day"] > 0, "date": not routers[qid]["date rule"]}
        q["past_by_date"], q["now_by_model"] = bool(routers[qid]["date rule"]), now["model"]
        for r, is_now in now.items():
            for mark, plain in (("B", "A"), ("D", "C")):
                q["right"][f"{mark} {r}"] = q["right"][plain if is_now else "P"]
        q["right"]["G"] = printed[qid]["right"] if qid in printed else None
    return T


D = {(m, s): load(m, s) for m in MODEL for s in SET}
FIRST = json.load(open(f"{DEST}/ref2.json", encoding="utf-8"))
OUT, BAD = {}, []


def check(name, mine, other, tol=1e-9):
    ok = abs(float(mine) - float(other)) <= tol
    OUT[name] = [float(mine), float(other), ok]
    if not ok:
        BAD.append(name)
    print(f"{'ok ' if ok else 'DIFF'} {name}: {mine} / {other}")


def gain(T, qs, a, b):
    """points per question about a changed pair at 17/78 past questions, and the per-unit parts of it"""
    kinds = {k: [q for q in qs if T[q]["kind"] == k] for k in ("now", "past", "other")}
    weight = {"now": 1 - PI, "past": PI, "other": len(kinds["other"]) / (len(kinds["now"]) + len(kinds["past"]))}
    total = sum(weight[k] * np.mean([T[q]["right"][a] - T[q]["right"][b] for q in v]) for k, v in kinds.items() if v)
    return 100 * float(total), kinds, weight


def interval(T, kinds, weight, a, b, seed, draws=4000):
    units = sorted({T[q]["unit"] for v in kinds.values() for q in v})
    at = {u: i for i, u in enumerate(units)}
    g = np.random.default_rng(seed)
    W = np.zeros((draws, len(units)))
    for i, row in enumerate(g.integers(0, len(units), (draws, len(units)))):
        W[i] = np.bincount(row, minlength=len(units))
    acc = np.zeros(draws)
    for k, v in kinds.items():
        if not v:
            continue
        S, N = np.zeros(len(units)), np.zeros(len(units))
        for q in v:
            S[at[T[q]["unit"]]] += T[q]["right"][a] - T[q]["right"][b]
            N[at[T[q]["unit"]]] += 1
        acc += weight[k] * np.divide(W @ S, W @ N, out=np.zeros(draws), where=W @ N > 0)
    return 100 * np.quantile(acc, [0.025, 0.975])


def flip(T, kinds, weight, a, b, seed, draws=100000):
    units = sorted({T[q]["unit"] for v in kinds.values() for q in v})
    at = {u: i for i, u in enumerate(units)}
    part = np.zeros(len(units))
    for k, v in kinds.items():
        for q in v:
            part[at[T[q]["unit"]]] += weight[k] * (T[q]["right"][a] - T[q]["right"][b]) / len(v)
    seen = abs(part.sum())
    g = np.random.default_rng(seed)
    hit = 0
    for _ in range(draws // 5000):
        signs = g.choice((-1.0, 1.0), (5000, len(units)))
        hit += int((np.abs(signs @ part) >= seen - 1e-12).sum())
    return (hit + 1) / (draws + 1)


def holm(p):
    order = sorted(range(len(p)), key=p.__getitem__)
    adj, top = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = top
    return adj


# R1
vm = {m: D[m, "validmem"] for m in MODEL}
for m in MODEL:
    theirs = [q for q, x in vm[m].items() if x["kind"] == "past" and not x["made"]]
    F = FIRST["R1"][f"{m}.validmem.authors.all"]
    check(f"R1 {m} authors' past n", len(theirs), F["n"])
    check(f"R1 {m} authors' past losses", sum(vm[m][q]["cal"] for q in theirs), FIRST["R1"][f"{m}.validmem.authors.losses"]["n"])
    check(f"R1 {m} date rule takes for past", sum(vm[m][q]["past_by_date"] for q in theirs), F["date rule takes for past"])
    check(f"R1 {m} model reads as present", sum(vm[m][q]["now_by_model"] for q in theirs), F["model reads as present"])
    for mine, key in (("P", "P"), ("A", "A"), ("B model", "B|with the day"), ("B date", "B|date rule"), ("G", "G")):
        check(f"R1 {m} right, {key}", sum(vm[m][q]["right"][mine] for q in theirs), F["right"][key])
study = sum(x["kind"] == "past" and x["made"] for s in SET for x in D["q8b", s].values())
authors = sum(x["kind"] == "past" and not x["made"] for s in SET for x in D["q8b", s].values())
OUT["past, study"], OUT["past, authors"] = study, authors
print("past questions, study / authors:", study, authors)

# R2
FAM = {"close - show": ("A", "P"), "marks model - show": ("B model", "P"), "marks date rule - show": ("B date", "P"), "printed - show": ("G", "P"), "printed - marks date rule": ("G", "B date")}
seed = 7
for name, (a, b) in FAM.items():
    vals, ps, lo, hi = [], [], 0, 0
    for s in SET:
        for m in MODEL:
            T = D[m, s]
            qs = [q for q in T if not T[q]["cal"] and T[q]["right"][a] is not None and T[q]["right"][b] is not None]
            v, kinds, weight = gain(T, qs, a, b)
            seed += 1
            ci = interval(T, kinds, weight, a, b, seed)
            lo, hi = lo + (ci[1] < 0), hi + (ci[0] > 0)
            vals.append(v)
            ps.append(flip(T, kinds, weight, a, b, seed + 1000))
    adj = holm(ps)
    F = FIRST["R2"][name]
    for c, v in zip(F["cases"], vals):
        check(f"R2 {name}, {c['set']} {c['model']}, points", v, c["value"], 1e-6)
    check(f"R2 {name}, intervals above zero", hi, F["interval above zero"])
    check(f"R2 {name}, intervals below zero", lo, F["interval below zero"])
    check(f"R2 {name}, Holm above", sum(q < 0.05 and v > 0 for q, v in zip(adj, vals)), F["holm above"])
    check(f"R2 {name}, Holm below", sum(q < 0.05 and v < 0 for q, v in zip(adj, vals)), F["holm below"])

# R3: measured and predicted change by design and kind, grouped by moment of the test
results = {(m, s): json.load(open(f"{RUN}/{MODEL[m]}_{SET[s]}/result.json", encoding="utf-8")) for m in MODEL for s in SET}


def losses(m, s, which):
    R = results[m, s]
    if s == "real":
        base = R["losses on half A"]["b"]["right with all notes"]
        x = R["stamp"]["losses of half A" if which == "own" else "losses on dialogues"]
        return {**x, "c1": base, "c0": 0.0}
    return R["stamps"][1 if which == "own" else 0]["losses"]


MOMENT = {"A": "arrival", "E": "arrival", "B": "arrival", "F": "arrival", "C": "question", "D": "question"}
NAME_OF = {"A": "A", "E": "E", "B": "B model", "F": "F", "C": "C", "D": "D model"}
cells = []
for which in ("other sets", "own"):
    for (m, s), T in D.items():
        L = losses(m, s, which)
        designs = [d for d in ("A", "E", "B", "F", "C", "D") if d in next(iter(T.values()))["eff"]]
        for d in designs:
            for k in ("now", "past", "other"):
                v = [x for x in T.values() if x["kind"] == k and not (which == "own" and x["cal"])]
                if not v:
                    continue
                measured = 100 * np.mean([x["right"][d] - x["right"]["P"] for x in v])
                f = np.mean([x["eff"][d] == "f" for x in v])
                h = np.mean([x["eff"][d] == "h" for x in v])
                c = {"now": L["c1"], "past": L["c"], "other": L["c0"]}[k]
                predicted = 100 * ((L["b"] * f if k == "now" else 0.0) - c * h)
                cells.append((which, k, MOMENT[d], abs(measured), abs(measured - predicted)))
for which in ("other sets", "own"):
    for k in ("now", "past", "other"):
        for mo in ("arrival", "question"):
            v = [c for c in cells if c[:3] == (which, k, mo)]
            F = FIRST["R3"][f"{which}.{k}.{mo}"]
            check(f"R3 {which} {k} {mo}, cells", len(v), F["cells"])
            check(f"R3 {which} {k} {mo}, measured", np.mean([c[3] for c in v]), F["measured"], 1e-6)
            check(f"R3 {which} {k} {mo}, error", np.mean([c[4] for c in v]), F["error"], 1e-6)
    v = [c for c in cells if c[0] == which]
    check(f"R3 {which} all, ratio", np.mean([c[4] for c in v]) / np.mean([c[3] for c in v]), FIRST["R3"][f"{which}.all"]["ratio"], 1e-6)

# R4
check("R4 compared questions", sum(not x["cal"] for s in SET for x in D["q8b", s].values()), sum(FIRST["R4"]["compared"].values()))
for m in MODEL:
    v = [x for x in D[m, "memora"].values() if x["kind"] == "now" and not x["cal"]]
    check(f"R4 b by labels, memora present compared, {m}", 100 * np.mean([x["right"]["L1"] - x["right"]["P"] for x in v]), FIRST["R4"][f"b by labels, memora present, compared, {m}"]["points"], 1e-6)

# R7
for s in SET:
    for m in MODEL:
        v = [x for x in D[m, s].values() if x["kind"] == "now" and not x["cal"]]
        spoilt = 100 * np.mean([max(x["right"]["L1"] - x["right"]["P"], 0) for x in v])
        F = FIRST["R7"][f"{m}.{s}"]
        check(f"R7 {m} {s}, s", spoilt, F["spoilt by an outdated note, percent"], 1e-6)
        check(f"R7 {m} {s}, ceiling", (1 - PI) * spoilt, F["ceiling"], 1e-6)
        check(f"R7 {m} {s}, b", 100 * np.mean([x["right"]["L1"] - x["right"]["P"] for x in v]), F["b by labels"], 1e-6)

# R6: own reading of the release and own draws (fewer splits), so values agree up to the noise of the draws
def state(r):
    if r["current@5_text"] == 0:
        return "lost"
    return "both" if r["contamination@5_text"] > 0 else "clean"


ways, lists = {}, {}
for f in sorted(glob.glob(f"{REPO}/results/stalebench_sysreader_*.json")):
    d = json.load(open(f, encoding="utf-8"))
    for pol, arms in d["by_config"]["anchor_free"].items():
        for arm, a in arms.items():
            name = pol if "(" not in pol else pol + "|" + os.path.basename(f)
            if (name, arm) not in ways:
                ways[name, arm] = ([state(r) for r in a["retrieval_records"]], [int(r["correct"]) for r in a["readers"]["qwen2.5:14b"]["records"]])
                lists[name, arm] = [json.dumps(r, sort_keys=True) for r in a["retrieval_records"]]
use = [k for k in ways if "oracle" not in k[0] and k[1] != "read_keyed" and not (k[0] == "time-rerank" and k[1] == "as_is")]
st0, right0 = ways["cosine-rag", "as_is"]
z = [i for i in range(len(st0)) if st0[i] == "both"]
R_ = np.array([[ways[k][1][i] for i in z] for k in use], float)
C_ = np.array([[ways[k][0][i] == "clean" for i in z] for k in use], float)
L_ = np.array([[ways[k][0][i] == "lost" for i in z] for k in use], float)
oracle = ways["keep-latest-oracle", "as_is"][1]
gain_ = np.array([oracle[i] - right0[i] for i in z], float)
base_ = np.array([right0[i] for i in z], float)
kbar = float(np.mean([len({lists[k][i] for k in use}) for i in z]))
check("R6 ways", len(use), FIRST["R6"]["ways"])
check("R6 facts", len(z), FIRST["R6"]["facts"])
check("R6 distinct measures per fact", kbar, FIRST["R6"]["distinct retrieval measures per fact, mean (lower bound of distinct lists)"], 1e-9)
g = np.random.default_rng(99)
half = len(z) // 2
for n in ("12", "24", "48", str(half)):
    F = FIRST["R6"]["n"][n]
    ns = F["sample facts at equal answers"]
    tot = np.zeros(2)
    count = 0
    for _ in range(4000):
        perm = g.permutation(len(z))
        for cal, sco in ((perm[:half], perm[half:]), (perm[half:], perm[:half])):
            take = g.permutation(cal)[: min(int(n), len(cal))]
            seen = R_[:, take[: min(ns, len(take))]].mean(1)
            b = max(gain_[take].mean(), 0.0)
            pred = b * C_[:, take].mean(1) - base_[take].mean() * L_[:, take].mean(1)
            score = R_[:, sco].mean(1)
            for j, x in enumerate((pred, seen)):
                tot[j] += score.max() - score[x >= x.max() - 1e-12].mean()
            count += 1
    mine = 100 * tot / count
    check(f"R6 n={n}, cost model regret", mine[0], F["cost model"], 0.2)
    check(f"R6 n={n}, measured accuracy regret", mine[1], F["measured accuracy"], 0.2)

json.dump({"checks": OUT, "differences": BAD}, open(f"{DEST}/ref2_second.json", "w", encoding="utf-8"), indent=1, default=float)
print(len(BAD), "differences")
sys.exit(1 if BAD else 0)
