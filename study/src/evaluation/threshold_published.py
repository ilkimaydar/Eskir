"""The invalidation threshold of gpt-4o with its interval, from the answers that Izgorodin and Timoshina published, in four ways of counting their 78 questions. b is the accuracy with the newer session alone minus that
with both on present questions, c the accuracy with both minus that with the newer one alone on past questions, a loss below zero counts as zero. The two kinds of question are
resampled independently, 20,000 times. No model runs. Usage: python3 threshold_published.py FOLDER_OF_MERGE_ACCOUNTABILITY [FOLDER_OF_RESULTS]"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D, SAVE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "out")
os.makedirs(SAVE, exist_ok=True)
os.chdir(ROOT)
LAB = "src/facts/labels/lme_pass1.tsv"
FILES = [f"{D}/answers_store_both.jsonl", f"{D}/answers_invalidated.jsonl", f"{D}/question_classes.csv"]
both, newer = ({r["question_id"]: float(bool(r["correct"])) for r in map(json.loads, open(f, encoding="utf-8"))} for f in FILES[:2])
cls = {r["question_id"]: r["class"] for r in csv.DictReader(open(FILES[2], encoding="utf-8"))}
lab = {r["id"]: r["asks"] for r in csv.DictReader(open(LAB, encoding="utf-8"), delimiter="\t")}
assert set(cls) == set(lab) and len(cls) == 78
asked = lambda q: not q.endswith("_abs")                    # noqa: E731  the question asks for something that was mentioned
WAYS = {"classes of the source": ([q for q in cls if cls[q] == "current-value"], [q for q in cls if cls[q] == "lookback"]),
        "the same, without questions about something never mentioned": ([q for q in cls if cls[q] == "current-value" and asked(q)], [q for q in cls if cls[q] == "lookback" and asked(q)]),
        "our labels, past or both values needed": ([q for q in lab if lab[q] == "now"], [q for q in lab if lab[q] in ("past", "both")]),
        "our labels, past alone": ([q for q in lab if lab[q] == "now"], [q for q in lab if lab[q] == "past"])}
G, N = np.random.default_rng(20261224), 20000
out = {}
for name, (now, past) in WAYS.items():
    u, v = np.array([newer[q] - both[q] for q in now]), np.array([both[q] - newer[q] for q in past])
    pi = len(past) / (len(past) + len(now))
    b, c = max(u.mean(), 0), max(v.mean(), 0)
    B, C = np.maximum(u[G.integers(0, len(u), (N, len(u)))].mean(1), 0), np.maximum(v[G.integers(0, len(v), (N, len(v)))].mean(1), 0)
    T = np.where(B + C > 0, B / np.maximum(B + C, 1e-12), 0)
    ends = lambda x: [round(float(z), 4) for z in np.percentile(x, [2.5, 97.5])]                 # noqa: E731
    lim = lambda t: (t - pi) / (1 - pi)                     # noqa: E731
    out[name] = {"present": len(now), "past": len(past), "b": round(float(b), 4), "b interval": ends(B), "c": round(float(c), 4), "c interval": ends(C), "threshold": round(float(b / (b + c)), 4), "threshold interval": ends(T),
                 "share of past questions": round(pi, 4), "limit": round(float(lim(b / (b + c))), 4), "limit interval": ends(lim(T))}
json.dump({"ways": out}, open(os.path.join(SAVE, "threshold.json"), "w", encoding="utf-8"), indent=1)
for k, r in out.items():
    print(k, r)
