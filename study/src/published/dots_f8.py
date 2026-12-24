"""One file of dots for figure F8 (predicted against measured change), published answers only: the 28 cells of PUB2 and the 12 of PUB2b. Usage: python3 -B dots_f8.py <out.csv>"""
import csv
import json
import os
import sys

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", 'published/PUB2'); rows = []
NAME = {"reconsolidation": "overwrite above a similarity limit", "lexical-key": "overwrite by exact name", "fuzzy-key": "overwrite by similar name, search by similarity", "fuzzy-rw-key": "overwrite by similar name"}
SYS = {"chroma_01118_run2": "Mem0 0.1.118, writer Qwen2.5-14B", "tp_qwen": "Mem0 0.1.118, third-person prompt, writer Qwen2.5-14B", "tp_glm": "Mem0 0.1.118, third-person prompt, writer GLM-4.6", "chroma_2011_run2": "Mem0 2.0.11, writer Qwen2.5-14B", "graphiti_qwen14b": "Graphiti", "langmem_qwen": "LangMem, writer Qwen2.5-14B", "langmem_glm": "LangMem, writer GLM-4.6", "erase_qwen": "ERASE (rebuilt), writer Qwen2.5-14B", "erase_glm": "ERASE (rebuilt), writer GLM-4.6"}
for r in csv.DictReader(open(H + "/published_account.csv", encoding="utf-8")):
    if r["group"] == "tested":
        n = NAME.get(r["design"]) or SYS[r["design"].split(" | ")[1]] + (", valid edges first" if r["arm"] == "valid_first" else "")
        rows.append({"study": "StaleBench, 150 facts", "reader": "Qwen2.5-14B", "print": "no dates", "names": r["naming"], "memory": n, "kind": "rule" if r["design"] in NAME else "system", "n": r["n"], "p1": r["p1"], "p2": r["p2"], "predicted": r["predicted (A)"], "measured": r["measured"], "low": r["low"], "high": r["high"], "seen before the plan": "average" if r["unseen"] == "False" else "no"})
for k, v in json.load(open(H + "/stale_readers.json"))["rows"].items():
    m, p = k.split(", ")
    for d, x in v["designs"].items():
        if d in NAME:
            rows.append({"study": "StaleBench, 468 facts", "reader": {"glm-4.6": "GLM-4.6"}.get(m, "Qwen2.5-14B"), "print": p, "names": "full names", "memory": NAME[d], "kind": "rule", "n": x["n"], "p1": x["p1"], "p2": x["p2"], "predicted": x["predicted"], "measured": x["measured"], "low": x["low"], "high": x["high"], "seen before the plan": "average"})
with open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "dots;", {(r["reader"], r["print"]) for r in rows})
