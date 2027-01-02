"""Second count of the choice by accuracy on a calibration sample (first: pick.py). Standard library only, exact fractions, no code shared with the first.
Usage: python3 second_pick.py results/paper/large_rows.csv results/paper/large.json
Same definitions: ValidMem and Memora, sample = rows with calibration 1, scored on the rows with calibration 0; shares 0, 1/20, ..., 1 and 17/78; ties to the design named first."""
import csv
import json
import sys
from fractions import Fraction as F

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8", newline="")))
picks_acc = json.load(open(sys.argv[2], encoding="utf-8"))["h3"]
col = dict(P="right_all", A="right_close", B="right_mark", C="right_asked", D="right_asked_route", Bd="right_mark_date", Bw="right_mark_word", Dd="right_asked_date", G="right_printed")
five, nine = ["P", "A", "B", "C", "D"], list(col)
tally = {}
for r in rows:
    for d in nine:
        t = tally.setdefault((r["model"], r["set"], r["calibration"], r["kind"], d), [0, 0])
        t[0] += int(r[col[d]] or 0)
        t[1] += 1
shares = [F(i, 20) for i in range(21)]
total = {k: F(0) for k in ("rule five", "rule nine", "own", "other sets", "show all", "close at once")}
for s in ("validmem", "memora"):
    for m in ("q8b", "phi4"):
        n = {k: tally[m, s, "0", k, "P"][1] for k in ("present", "past", "other")}
        lam = F(n["other"], n["present"] + n["past"])

        def value(half, d, pi):
            part = {k: F(*tally[m, s, half, k, d]) for k in n}
            return (1 - pi) * part["present"] + pi * part["past"] + lam * part["other"]

        top = {pi: max(value("0", d, pi) for d in five) for pi in shares}
        for tag, ds in (("rule five", five), ("rule nine", nine)):
            chosen = []
            for pi in shares + [F(17, 78)]:
                bv, bd = None, None
                for d in ds:
                    x = value("1", d, pi)
                    if bv is None or x > bv:
                        bv, bd = x, d
                chosen.append(bd)
            total[tag] += sum(top[pi] - value("0", d, pi) for pi, d in zip(shares, chosen)) / 21
            d = chosen[-1]
            print(m, s, tag, "".join(chosen[:-1]), "at 17/78:", d, "gain over show all %.3f" % float(100 * (value("0", d, F(17, 78)) - value("0", "P", F(17, 78)))))
        for which in ("own", "other sets"):
            total[which] += sum(top[pi] - value("0", d, pi) for pi, d in zip(shares, picks_acc[f"designs chosen, {which}, {m}.{s}"])) / 21
        total["show all"] += sum(top[pi] - value("0", "P", pi) for pi in shares) / 21
        total["close at once"] += sum(top[pi] - value("0", "A", pi) for pi in shares) / 21
print("mean regret, points:", {k: round(float(100 * v / 4), 4) for k, v in total.items()})
# the loss of an outdated note on all present questions of each set: lists by labels minus all notes, per question of the set
for s in ("real", "validmem", "memora"):
    for m in ("q8b", "phi4"):
        v = [int(r["right_labels"]) - int(r["right_all"]) for r in rows if r["set"] == s and r["model"] == m and r["kind"] == "present"]
        print("labels minus all notes, present,", m, s, "%.2f of %d all; " % (100 * sum(v) / len(v), len(v)), sum(x != 0 for x in v), "differ")
