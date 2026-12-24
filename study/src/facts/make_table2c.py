"""Table 2 and the curves of the trade-off figure on Wikidata without the filter of TempReason (MEM-38b), in the columns of tables/table2_questions.csv.
Usage: python3 make_table2c.py unfiltered/out/result.json QUESTIONS.csv CURVES.csv"""
import csv, json, sys
R = json.load(open(sys.argv[1])); N = {"P35": "head of state", "P127": "owner", "P69": "school", "P6": "head of government", "P488": "chair", "P286": "coach", "P102": "party", "P108": "employer", "P54": "sports team", "P39": "position held"}
W = ("right", "all right", "outdated shown", "clean", "loses its own fact"); T = R["tables"]
with open(sys.argv[2], "x", newline="") as f:
    w = csv.writer(f); w.writerow(["keys", "group", "questions", "subjects", "rule", *[c + x for c in W for x in ("", ", low", ", high")]]); n = 0
    for keys, t in T.items():
        for group, S in [("all ten", t["table 2"]), ("every relation counts the same", t["mean of the relations"]), *[(f"{p} {N[p]}", t["per relation"][p]) for p in N if p in t["per relation"]]]:
            for rule in R["rules"]:
                if f"{rule} | right" in S: w.writerow([keys, group, S.get("questions", t["table 2"]["questions"]), S.get("subjects", t["table 2"]["subjects"]), rule, *[v for c in W for v in S[f"{rule} | {c}"]]]); n += 1
with open(sys.argv[3], "x", newline="") as f:
    w = csv.writer(f); w.writerow(["keys", "rule", "step", *[c + x for c in ("outdated", "lost") for x in ("", "_lo", "_hi")]]); m = 0
    for keys, t in T.items():
        S = t["sweeps"]
        for name, pre in (("list of kinds", "relation"), ("both values", "finer"), ("wait some months", "after")):
            for k in sorted(x[:-5] for x in S if x.startswith(pre + " ") and x.endswith(" lost")): w.writerow([keys, name, k, *S[k + " outdated"], *S[k + " lost"]]); m += 1
print(n, "rows of rules,", m, "points of curves"); A = T["all keys"]["sweeps"]
for k, v in A.items():
    if "at " in k: print(f"{k:60s}", [round(100 * x, 2) for x in v])
