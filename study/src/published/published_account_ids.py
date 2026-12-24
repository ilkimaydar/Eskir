"""Second count of the states in the systems track of StaleBench (asked for by the design step on finding T9 of the second program, after the first look): by statement instead of by name.
The release keeps for every shown memory the statement that wrote it last; "current@5" and "contamination@5" use this. A memory whose text was not rewritten although a newer
statement touched it counts as current there, so for systems that rewrite the count by name is the better one, for overwriting rules the count by statement.
Usage: python3 -B published_account_ids.py <folder results> <folder with published_account.json>"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from published_account import BASE, LADDER, NAMING, group                    # noqa: E402

res, out = sys.argv[1:3]
b, c1 = json.load(open(os.path.join(out, "published_account.json")))["losses (A), b and c1"]["qwen2.5:14b"]
X = {}
for f in sorted(glob.glob(os.path.join(res, "stalebench_sysreader_*.json"))):
    tag = os.path.basename(f)[len("stalebench_sysreader_"):-len(".json")]
    for nam, cell in json.load(open(f, encoding="utf-8"))["by_config"].items():
        for pol, arms in cell.items():
            for arm, a in arms.items():
                r = a["retrieval_records"]; k = (NAMING[nam], pol if pol in LADDER else f"{pol} | {tag}", arm)
                X[k] = {"ok": np.array([x["correct"] for x in a["readers"]["qwen2.5:14b"]["records"]], float), "name": (np.array([x["current@5_text"] for x in r], bool), np.array([x["contamination@5_text"] for x in r], bool)), "statement": (np.array([x["current@5"] for x in r], bool), np.array([x["contamination@5"] for x in r], bool))}
R = {"losses": [b, c1], "rows": []}
for (nam, pol, arm), x in sorted(X.items()):
    if group(pol, arm) != "tested":
        continue
    B = X[nam, BASE, "as_is"]; row = {"names": nam, "memory": pol, "arm": arm}
    for w in ("name", "statement"):
        c = B[w][1]; k = c.sum(); p1, p2 = (x[w][0] & ~x[w][1] & c).sum() / k, (~x[w][0] & c).sum() / k
        row.update({f"n, by {w}": int(k), f"p1, by {w}": round(float(p1), 3), f"p2, by {w}": round(float(p2), 3), f"predicted, by {w}": round(100 * float(b * p1 - c1 * p2), 1), f"measured, by {w}": round(100 * float((x["ok"] - B["ok"])[c].mean()), 1)})
    R["rows"].append(row)
for nam in NAMING.values():
    for w in ("name", "statement"):
        for part, sel in (("all 14", lambda r: True), ("the ten rows of systems", lambda r: r["memory"] not in LADDER), ("the four overwriting rules", lambda r: r["memory"] in LADDER)):
            q = [r for r in R["rows"] if r["names"] == nam and sel(r)]; e = np.mean([abs(r[f"predicted, by {w}"] - r[f"measured, by {w}"]) for r in q]); z = np.mean([abs(r[f"measured, by {w}"]) for r in q])
            R[f"{nam}, states by {w}, {part}"] = {"error": round(float(e), 2), "of 'nothing changes'": round(float(z), 2), "ratio": round(float(e / z), 3)}
json.dump(R, open(os.path.join(out, "states_by_statement.json"), "w"), indent=1)
for r in R["rows"]:
    print("%-11s %-52s %-11s name %.2f %.2f %6.1f of %6.1f | statement %.2f %.2f %6.1f of %6.1f" % (r["names"], r["memory"][:52], r["arm"], r["p1, by name"], r["p2, by name"], r["predicted, by name"], r["measured, by name"], r["p1, by statement"], r["p2, by statement"], r["predicted, by statement"], r["measured, by statement"]))
print(json.dumps({k: v for k, v in R.items() if k not in ("rows", "losses")}, indent=1))
