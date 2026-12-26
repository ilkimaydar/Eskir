"""Last counts (26 December 2026), all from stored rows and lists, no language model:
 1  Memora: the questions about the present whose needed note comes into view once the outdated notes are hidden (count_room.py, plan plans/PLAN_MEM53.md): what they could add to the
    change of each design against showing all notes, on all drawn questions but those behind the own losses, at 17/78 past questions. The other questions that were left out count as unchanged.
 2  Wikidata: closing every relation against closing by the list if any value that holds is a right answer (second reading of the need; the first one stands in revision.py)
 3  what the cost model would choose in the six cases of the main run if the plain rules were among the designs, and what the chosen design changed
 4  the bound (1 - pi) b of the smallest model with the two losses that its predictions used
 5  units that are drawn again
Writes last.json and room_table.csv. Usage: python3 last.py FOLDER_OF_STALEBENCH [FOLDER_OF_RESULTS]      the first is public/stalebench of src/fetch_public.py"""
import collections
import csv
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
import published_account as PA                              # noqa: E402

OUT, PI, B = {}, 17 / 78, 20000
read = lambda p, **k: list(csv.DictReader(open(p, encoding="utf-8", newline=""), **k))         # noqa: E731
ends = lambda x: [round(float(v), 4) for v in np.quantile(x, (.025, .975))]                   # noqa: E731

# ---- 1
room, Q = json.load(open("results/paper/room.json", encoding="utf-8")), [r for r in read("results/paper/room_questions.csv") if r["set"] == "memora"]
L = [r for r in read("results/paper/large_rows.csv") if r["set"] == "memora"]
people = sorted({r["unit"] for r in L} | {r["unit"] for r in Q})
W = np.vstack([np.ones(len(people)), np.random.default_rng(20261226).multinomial(len(people), [1 / len(people)] * len(people), size=B)]).astype(float)
DES = (("close at once", "right_close", 1), ("mark and route, date rule", "right_mark_date", 1), ("by labels", "right_labels", 1), ("marks printed, nothing hidden", "right_printed", 0))
table = {(r["design"], r["key"]): r for r in read("results/paper/large_table.csv")}
KEY = {"close at once": "memora|A", "mark and route, date rule": "memora|B|date rule", "by labels": "memora|L1", "marks printed, nothing hidden": "memora|G"}
rows = {}
for m in ("q8b", "phi4"):
    all_, mine = [r for r in L if r["model"] == m], [r for r in L if r["model"] == m and r["calibration"] == "0"]
    share = float(np.mean([int(r["right_labels"]) for r in all_ if r["kind"] == "present"]))
    OUT[f"room.{m}.share"] = {"value": round(100 * share, 3), "of": sum(r["kind"] == "present" for r in all_)}
    for name, col, hides in DES:
        old = next(r for (d, k), r in table.items() if k == KEY[name])
        r_ = rows.setdefault(name, {"design": name})
        r_ |= {f"{m}.read": float(old[f"{m}.meas"]), f"{m}.read.lo": float(old[f"{m}.lo"]), f"{m}.read.hi": float(old[f"{m}.hi"])}
        for tag, gain in (("none", 0.0), ("same", share), ("every", 1.0)):
            T = {}
            for k in ("present", "past", "other"):
                g, n = np.zeros(len(people)), np.zeros(len(people))
                for r in mine:
                    if r["kind"] == k:
                        g[people.index(r["unit"])] += int(r[col]) - int(r["right_all"])
                        n[people.index(r["unit"])] += 1
                for r in Q:
                    if r["kind"] == k:
                        g[people.index(r["unit"])] += hides * gain * int(r["enters"]) * (k == "present")
                        n[people.index(r["unit"])] += 1
                T[k] = (W @ g, np.maximum(W @ n, 1e-9), float(n.sum()))
            lam = T["other"][2] / (T["present"][2] + T["past"][2])
            v = 100 * sum(f * T[k][0] / T[k][1] for k, f in (("present", 1 - PI), ("past", PI), ("other", lam)))
            OUT[f"room.{m}.{KEY[name].split('|', 1)[1]}.{tag}"] = {"value": round(float(v[0]), 3), "lo": ends(v[1:])[0], "hi": ends(v[1:])[1], "questions": int(sum(x[2] for x in T.values()))}
            r_ |= {f"{m}.{tag}": float(v[0]), f"{m}.{tag}.lo": ends(v[1:])[0], f"{m}.{tag}.hi": ends(v[1:])[1]}
c, chk = room["counts"]["memora"], room["check"]["memora"]
IN, NOT, C30, L12 = "needed note comes into view once the outdated notes are hidden", "needed note not in view", "needed note among the 30 candidates", "needed note in view on a list of twelve"
for k in ("present", "past", "other"):
    OUT |= {f"room.enter.{k}": {"value": c[k].get(IN, 0), "of": c[k]["left out"], "drawn": c[k]["drawn"]}, f"room.not.{k}": {"value": c[k][NOT]}, f"room.among30.{k}": {"value": c[k][C30]}, f"room.twelve.{k}": {"value": c[k][L12]}}
OUT |= {"room.beside.present": {"value": c["present"]["needed note in view, but no outdated one beside it"]}, "room.edge": {"value": sum(v["at the edge, needed note in view on the new list"] for v in c.values())}, "room.left.memora": {"value": sum(v["left out"] for v in c.values())},
        "room.left.all": {"value": sum(v.get("left out", 0) for t in room["counts"].values() for v in t.values())}, "room.drawn.all": {"value": 300 + sum(v["drawn"] for t in room["counts"].values() for v in t.values())},
        "room.enter.validmem": {"value": sum(v.get(IN, 0) for v in room["counts"]["validmem"].values())}, "room.differ": {"value": chk["on one side only"]}, "room.same.ten": {"value": chk["same ten notes shown"], "of": chk["in both"]}}
assert OUT["room.drawn.all"]["value"] - OUT["room.left.all"]["value"] == len(read("results/paper/large_rows.csv")) // 2 and OUT["room.enter.validmem"]["value"] == 0
assert {r["question"] for r in Q}.isdisjoint({r["question"] for r in L}) and len(Q) + len(L) // 2 == 360
with open(os.path.join(SAVE, "room_table.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, list(next(iter(rows.values()))))
    w.writeheader()
    w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows.values())

# ---- 2
R = list(csv.DictReader(gzip.open("results/facts/MEM-38b/questions.tsv.gz", "rt", encoding="utf-8", newline=""), delimiter="\t"))
own, out, C, S = (np.array([int(r[k]) for r in R]) for k in ("own_rank_rel", "outdated_rank_rel", "C_right", "S_right"))
fa, la, fl, ll = ((out > 0) & (out <= 10) & (C == 1)).mean(), (C == 0).mean(), ((out > 0) & (out <= 7) & (S == 1)).mean(), (S == 0).mean()
OUT["any.lost.all"], OUT["any.lost.list"], OUT["any.list.ratio"] = {"value": round(100 * la, 4)}, {"value": round(100 * ll, 4)}, {"value": round((fa - fl) / (la - ll), 4)}
facts, cache = PA.facts_of(f"{REPO}/release", PA.patterns(f"{REPO}/stalebench/templama.py")), {}
with gzip.open(f"{REPO}/release/llm_cache.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["model"] in (PA.SEEN, "glm-4.6"):
            cache.setdefault(r["model"], {})[r["prompt"]] = r["text"]
made = PA.made_lists(facts, cache, True)[0]
W2 = np.vstack([np.ones(len(facts)), np.random.default_rng(20261227).multinomial(len(facts), [1 / len(facts)] * len(facts), size=10000)]).astype(float) / len(facts)
rv = json.load(open("results/paper/revision.json", encoding="utf-8"))
for m, key in (("glm-4.6", "glm"), (PA.SEEN, "q25")):
    b, c1 = np.maximum(W2 @ PA.loss(made, m, range(len(facts)), "current alone", PA.BOTH), 0), W2 @ PA.loss(made, m, range(len(facts)), PA.BOTH, "outdated alone")
    assert abs(100 * b[0] - rv[f"threshold.{key}.year"]["b"]) < 0.01 and abs(100 * c1[0] - rv[f"threshold.{key}.year"]["c1"]) < 0.01
    d = 100 * (c1 * (la - ll) - b * (fa - fl))
    OUT[f"any.list.{key}.year"] = {"value": round(float(d[0]), 4), "lo": ends(d[1:])[0], "hi": ends(d[1:])[1], "how": "the list minus closing every relation, any value that holds is a right answer"}

# ---- 3
best = []
for s in ("real", "validmem", "memora"):
    for m in ("q8b", "phi4"):
        v = [r for r in read("results/paper/large_table.csv") if r["key"].split("|")[0] == s and r["key"].split("|")[1] not in ("G", "L1")]
        x = max(v, key=lambda r: float(r[f"{m}.other"]))
        best.append({"case": f"{s}.{m}", "design": x["key"], "predicted": round(float(x[f"{m}.other"]), 3), "measured": round(float(x[f"{m}.meas"]), 3), "lo": round(float(x[f"{m}.lo"]), 3), "hi": round(float(x[f"{m}.hi"]), 3)})
hide = [x for x in best if x["predicted"] > 0]
OUT["rules.choice"] = {"cases": best, "value": len(hide), "predicted": [min(x["predicted"] for x in hide), max(x["predicted"] for x in hide)], "measured": [min(x["measured"] for x in hide), max(x["measured"] for x in hide)]}

# ---- 4
used = [r["b"] for r in read("results/paper/losses_used.csv") if r["losses"].startswith(("The same, earlier state", "Qwen3-1.7B, own, real"))]
b_ = [float(x.split()[0]) for x in used]
assert len(b_) == 2 and abs(b_[0] - 12.9) < 0.05 and abs(b_[1] - 6.7) < 0.05, used
OUT["small.bound"] = {"dev": round((1 - PI) * b_[0], 3), "own": round((1 - PI) * b_[1], 3), "losses": b_}

# ---- 5
t = "results/reading/MEM-51/qwen3-8b_histories"
items = json.load(gzip.open(f"{t}/items.json.gz", "rt", encoding="utf-8"))
half = collections.defaultdict(set)
for r in read(f"{t}/rows.tsv", delimiter="\t"):
    half[r["half"]].add(items[r["id"]]["subject"] if r["id"] in items else r["id"].split("|")[1])
big = {s: len({r["unit"] for r in read("results/paper/large_rows.csv") if r["set"] == s}) for s in ("real", "validmem", "memora")}
assert len(half["B"]) == big["real"]
OUT["units"] = {"half": len(half["A"]), **big}
json.dump(OUT, open(os.path.join(SAVE, "last.json"), "w", encoding="utf-8"), indent=1)
for k, v in OUT.items():
    print(k, json.dumps(v)[:900])
