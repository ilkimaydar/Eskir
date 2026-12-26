#!/usr/bin/env python3
# Second count of MEM-53. Own program: only the stored candidate lists are read (tokens, marks of the printed lines, places), nothing is imported from the programs of the runs or from count_room.py.
# Usage: python3 second_count_53.py results/reading/MEM-53 results/reading/MEM-51. Rule of the list: notes are taken in the order of their rank until ten are shown; a note that would pass 1,500 tokens is skipped; equal lines are printed once;
# a hidden note leaves, the notes that were shown stay, the room is filled with the next candidates.
import json, sys, itertools
from fractions import Fraction
folder, stored = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")          # new lists; answers of the main run (question ids that it read)
def fill(order, weight, mark, start=(), limit=10):
    chosen, total, printed = list(start), sum(weight[i] for i in start), {mark[i] for i in start}
    for i in order:
        if len(chosen) == limit: return chosen
        if mark[i] in printed or total + weight[i] > 1500: continue
        chosen.append(i); total += weight[i]; printed.add(mark[i])
    return chosen
report, entered = {}, []
for name in ("validmem", "memora"):
    data = json.load(open(folder + "/room_" + name + ".json", encoding="utf-8")); tally = {}
    asked = {key.split("|")[0] for key in json.load(open(stored + "/phi-4_" + name + "/answers.json", encoding="utf-8"))}
    for item in data:
        n = len(item["rows"]); ranks = range(n)
        first = fill(ranks, item["tokens"], item["line"])
        if sorted(first) != sorted(item["shown"]): print("other list than the job:", item["qid"], sorted(first), item["shown"])
        good, bad = set(itertools.chain(*item["needed"])), set(itertools.chain(*item["outdated"]))
        def served(lst): return all(set(g) & set(lst) for g in item["needed"]) and len(item["needed"]) >= 1 and len(good) > 0
        gone = bad - good
        second = fill([i for i in ranks if i not in gone and i not in first], item["tokens"], item["line"], [i for i in first if i not in gone])
        see, stale = served(first), bool(bad & set(first))
        row = tally.setdefault(item["kind"], dict.fromkeys(("drawn", "read by the main run", "left out", "in view, nothing outdated beside", "not in view", "in view after hiding", "among 30", "in view on a list of twelve"), 0))
        row["drawn"] += 1
        if item["qid"] in asked: row["read by the main run"] += 1; continue
        row["left out"] += 1
        if see and item["kind"] == "now" and not stale: row["in view, nothing outdated beside"] += 1; continue
        row["not in view"] += 1; row["among 30"] += len(good) > 0 and all(item["needed"])
        row["in view on a list of twelve"] += served(fill(ranks, item["tokens"], item["line"], limit=12))
        if served(second): row["in view after hiding"] += 1; entered.append((name, item["kind"], item["qid"], min(good) + 1, len(gone & set(first))))
    report[name] = tally
print(json.dumps(report, indent=1)); print(len(entered), "enter:"); print(*entered, sep="\n")
