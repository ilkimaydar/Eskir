"""First count of MEM-53 (plan: plans/PLAN_MEM53.md, fixed before the run): needed notes that come into the list of ten because hiding makes room. Counted after the runs with a reading model.
Reads the candidate lists of all 745 drawn questions of ValidMem and Memora (results/reading/MEM-53/room_*.json, made by src/reading/list_room.py), compares them with the stored rows of the main
run for the 623 questions that were read, and counts over the 122 questions that the main run left out. What they could add to the measured changes: last.py.
Writes room.json and room_questions.csv. No language model. Usage: python3 -B count_room.py results/reading/MEM-53 FOLDER_OF_RESULTS"""
import collections
import csv
import hashlib
import json
import os
import sys

SRC = os.path.abspath(sys.argv[1])
HERE = os.path.dirname(os.path.abspath(__file__))
SAVE = os.path.abspath(sys.argv[2])
os.makedirs(SAVE, exist_ok=True)
MAIN = os.path.join(HERE, "..", "..", "results", "reading", "MEM-51")
KINDS = {"now": "present", "past": "past", "other": "other"}
OUT = {"source": {f: hashlib.sha256(open(f"{SRC}/{f}", "rb").read()).hexdigest() for f in ("room_validmem.json", "room_memora.json")}, "check": {}, "counts": {}}
rows = []
for s in ("validmem", "memora"):
    R = json.load(open(f"{SRC}/room_{s}.json", encoding="utf-8"))
    old = json.load(open(f"{MAIN}/qwen3-8b_{s}/cases.json", encoding="utf-8"))["cases"]
    here = {x["qid"]: x for x in R if x["read"]}
    both = [q for q in old if q in here]
    ten = lambda x, sh: {x["rows"][i] for i in sh}          # noqa: E731
    OUT["check"][s] = {"read in the main run": len(old), "would be read here": len(here), "in both": len(both), "on one side only": len(set(old) ^ set(here)), "same 30 candidates in the same order": sum(old[q]["rows"] == here[q]["rows"] for q in both),
                       "same ten notes shown": sum(ten(old[q], old[q]["shown"]) == ten(here[q], here[q]["shown"]) for q in both)}
    c = {k: collections.Counter() for k in KINDS}
    for x in R:                                             # the questions that the main run left out, judged on the lists built again
        k, q = x["kind"], x["qid"]
        c[k]["drawn"] += 1
        if q in old:
            c[k]["read"] += 1
            continue
        c[k]["left out"] += 1
        edge = x["read"]                                    # left out in the main run, but its needed note is in view on the list built again even with nothing hidden: a near tie at the last place
        a, b = x["holds"][0] and not edge, x["holds without outdated"][0]
        inside = bool(x["needed"]) and all(g for g in x["needed"])
        pl = min(p for g in x["needed"] for p in g) + 1 if inside else min((p for p in x.get("places among 200", {"current": []})["current"] if p), default="")
        c[k]["needed note in view, but no outdated one beside it"] += a
        c[k]["at the edge, needed note in view on the new list"] += edge
        if not a:
            c[k]["needed note not in view"] += 1
            c[k]["needed note among the 30 candidates"] += inside
            c[k]["needed note comes into view once the outdated notes are hidden"] += b
            c[k]["needed note in view on a list of twelve"] += inside and pl <= 12
        rows.append({"set": s, "kind": KINDS[k], "question": q, "unit": x["cluster"], "needed_in_view": int(a), "edge": int(edge), "place_of_needed": pl, "outdated_among_candidates": sum(map(len, x["outdated"])),
                     "outdated_in_view": sum(p in x["shown"] for g in x["outdated"] for p in g), "enters": int(b and not a), "text": x["question"]})
    OUT["counts"][s] = {KINDS[k]: dict(v) for k, v in c.items()}
with open(f"{SAVE}/room_questions.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)

json.dump(OUT, open(f"{SAVE}/room.json", "w", encoding="utf-8"), indent=1)
print(json.dumps({k: OUT[k] for k in ("check", "counts")}, indent=1))
