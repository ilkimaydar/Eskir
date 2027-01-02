"""Second count of the headline values of upg_analyses.py, with an own reader of the stored files (no import from eval_51, eval_cpu or upg_analyses).
Usage: python3 -B upg_second.py FOLDER    compares with FOLDER/upg.json (stored copy: results/paper) and ends with an error at the first value that differs"""
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "reading", "MEM-51")
U = json.load(open(f"{sys.argv[1]}/upg.json", encoding="utf-8"))
MODEL = {"q8b": "qwen3-8b", "phi4": "phi-4"}
checked = 0


def same(a, b, what, tol=1e-6):
    global checked
    if abs(a - b) > tol:
        sys.exit(f"DIFFERS {what}: {a} against {b}")
    checked += 1


def histories(m):
    """question -> kind, unit, right by design, read as present by the router"""
    d = f"{OUT}/{MODEL[m]}_histories"
    routers = json.load(open(f"{d}/routers.json", encoding="utf-8"))
    printed = json.load(open(f"{d}/printed.json", encoding="utf-8"))
    code = {"all notes": "P", "by rule, for present questions only": "L1", "every older note closed by rule": "L2"}
    q = {}
    with open(f"{d}/rows.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["half"] != "B":
                continue
            x = q.setdefault(r["id"], {"kind": {"present": "now"}.get(r["kind"], r["kind"]), "unit": r["id"].split("|")[1], "cal": False, "right": {}})
            name = code.get(r["design"], r["design"][0] if r["design"][1:2] == " " else r["design"])
            x["right"][name] = int(r["grade"] in ("right", "both"))
    for i, x in q.items():
        z = routers[i]
        x["present"] = {"day": z["with the day"] > 0, "date": not z["date rule"]}
        x["right"]["G"] = int(printed[i]["right"])
    return q


def dialogues(m, s):
    d = f"{OUT}/{MODEL[m]}_{s}"
    routers = json.load(open(f"{d}/routers.json", encoding="utf-8"))
    printed = json.load(open(f"{d}/printed.json", encoding="utf-8")) if os.path.exists(f"{d}/printed.json") else {}
    C = json.load(open(f"{d}/cases.json", encoding="utf-8"))
    names = [{"P show all": "P", "L close, by labels": "L2", "L wait, by labels": "L1"}.get(n, n[0]) for n in C["designs"]]
    q = {}
    for i, c in C["cases"].items():
        if not c["right"]:
            continue
        x = {"kind": c["kind"], "unit": c["cluster"], "cal": c["calibration"], "right": {n: int(v) for n, v in zip(names, c["right"])}, "case": c}
        z = routers[i]
        x["present"] = {"day": z["with the day"] > 0, "date": not z["date rule"]}
        if i in printed:
            x["right"]["G"] = int(printed[i]["right"])
        q[i] = x
    return q


def value(x, design):
    """right answer of a design that may have a router"""
    r = x["right"]
    if design in ("B|date rule", "B|with the day"):
        return r["A"] if x["present"]["date" if design == "B|date rule" else "day"] else r["P"]
    if design in ("D|date rule", "D|with the day"):
        return r["C"] if x["present"]["date" if design == "D|date rule" else "day"] else r["P"]
    return r[design]


def gain(Q, a, b):
    v = [x for x in Q.values() if not x["cal"] and (a != "G" or "G" in x["right"]) and (b != "G" or "G" in x["right"])]
    n = collections.Counter(x["kind"] for x in v)
    weight = {"now": 61 / 78, "past": 17 / 78, "other": n["other"] / (n["now"] + n["past"])}
    return 100 * sum(w * sum(value(x, a) - value(x, b) for x in v if x["kind"] == k) / n[k] for k, w in weight.items() if n[k])


cases = {(m, s): histories(m) if s == "real" else dialogues(m, s) for m in MODEL for s in ("real", "validmem", "memora")}

# components: test (ValidMem, Memora) and router
for (m, s), Q in cases.items():
    if s != "real":
        for moment in ("arrive", "ask"):
            found, false = [0, 0], [0, 0]
            for x in Q.values():
                c = x["case"]
                each = {str(k): v for k, v in c["each"][moment]}
                for field, acc in (("outdated", found), ("needed", false)):
                    places = set()
                    for g in c[field]:
                        places |= set(g)
                    for p in places:
                        if p < 20:
                            key = str(c["rows"][p] if moment == "arrive" else p)
                            acc[0] += int(any(float(z) > 0 for _, z in each.get(key, [])))
                            acc[1] += 1
            t = U["components"]["test"][f"{m}.{s}.{moment}"]
            assert [found, false] == [t["found"], t["false"]], (m, s, moment, found, false, t)
            checked += 2
    for r, short in (("with the day", "day"), ("date rule", "date")):
        now = [x for x in Q.values() if x["kind"] == "now"]
        past = [x for x in Q.values() if x["kind"] == "past"]
        z = U["components"]["router"][f"{m}.{s}.{r}"]
        assert [sum(not x["present"][short] for x in now), len(now)] == z["r1"] and [sum(x["present"][short] for x in past), len(past)] == z["r2"], (m, s, r)
        checked += 2

# multiplicity: the point estimates of all 36 cells
FAM = {"F1": ("B|date rule", "A"), "F2": ("B|with the day", "A"), "F3": ("G", "P"), "F4": ("B|date rule", "P"), "F5": ("D|date rule", "P"), "F6": ("L1", "P")}
NAMES = {"Real histories": "real", "ValidMem": "validmem", "Memora": "memora", "Qwen3-8B": "q8b", "phi-4": "phi4"}
for f, (a, b) in FAM.items():
    for c in U["multiplicity"][f]["cases"]:
        same(gain(cases[c["model"], c["set"]], a, b), c["value"], f"{f} {c['model']} {c['set']}")

# ablation: pooled point values
for x in U["ablation"]:
    a, b = x["compared"].split(" - ")
    use = [k for k in cases if x["cases"] == 6 or k[1] == "real"]
    if a in ("B|told",):
        continue
    same(sum(gain(cases[k], a, b) for k in use) / len(use), x["value"], x["component"])

# running cost
for m in MODEL:
    n, t = {"arrive": 0, "ask": 0}, {"arrive": 0.0, "ask": 0.0}
    for s in ("validmem", "memora"):
        R = json.load(open(f"{OUT}/{MODEL[m]}_{s}/result.json", encoding="utf-8"))
        for k in n:
            n[k] += R["tests"][k]["comparisons"]
            t[k] += R["tests"][k]["seconds"]
    same(20 * (t["ask"] / n["ask"]) / (t["arrive"] / n["arrive"]), U["cost"][m]["notes_per_question_at_which_asking_is_cheaper"], f"cost {m}")
print(f"second count: {checked} values equal")
