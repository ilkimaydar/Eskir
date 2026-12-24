"""How often a reading by hand agrees with the value match, which is the only judge of the study. 100 answers of the losses, 82 of ValidMem and 100 of Memora were read
without their marks. Label R: names the right value and does not take it back; O: gives the other value instead; N: gives neither; U: cannot be decided.
Usage: python3 -B score_by_hand.py FOLDER (results/reading/by_hand/dialogues, ValidMem or Memora; holds key.json and labels.tsv) [OUT.json]"""
import collections
import json
import os
import sys


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5
    return [round((c - h) / d, 3), round((c + h) / d, 3)]


def score(folder, labels, dest=None):
    key = json.load(open(os.path.join(folder, "key.json"))); L = dict(x.rstrip("\n").split("\t")[:2] for x in open(labels, encoding="utf-8") if x.strip())
    t, wrong = collections.Counter(), []
    for j, p in enumerate(key["drawn"], 1):
        lab, marked = L[str(j)], p["mark"] == "right"
        t[p["reader"], marked, "undecided" if lab == "U" else "agree" if (lab == "R") == marked else "differ"] += 1
        if lab != "U" and (lab == "R") != marked:
            wrong.append({"number": j, "label": lab, **p})
    out = {}
    for marked in (True, False):
        a, d, u = (sum(v for (r, m, w), v in t.items() if m == marked and w == x) for x in ("agree", "differ", "undecided"))
        out["marked right" if marked else "marked not right"] = {"agree": a, "differ": d, "undecided": u, "error rate": round(d / (a + d), 3), "interval": wilson(d, a + d)}
    N = key["population"]; right = sum(v for k, v in N.items() if k.endswith("marked right")); rest = sum(N.values()) - right
    e = (right * out["marked right"]["error rate"] + rest * out["marked not right"]["error rate"]) / (right + rest)
    out["all answers, weighted to the population"] = {"answers": right + rest, "agreement": round(1 - e, 3)}
    out["the answers that differ"] = wrong
    if dest:
        with open(dest, "x") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    score(sys.argv[1], os.path.join(sys.argv[1], "labels.tsv"), sys.argv[2] if len(sys.argv) > 2 else None)
