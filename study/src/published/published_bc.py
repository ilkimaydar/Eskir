"""What an outdated session costs a strong closed reader, from answers that others published (no model runs here).
Source: github.com/mnemoverse/merge-accountability, commit 7f575c1799, Apache-2.0, experiments/degenerate-baseline: gpt-4o-2024-08-06
answers the 78 update questions of LongMemEval with the newer evidence session alone and with both, dates shown, THE NEWER ONE
FIRST; verdicts by the same model with the benchmark's prompt. The manuscript is arXiv 2612.15556.
Usage: python3 -I published_bc.py <folder of the answers> <longmemeval_oracle.json> <out.json>"""
import csv
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "published_rules"))
import numpy as np                                             # noqa: E402
from memeval.bench import kind                                 # noqa: E402
from memeval.datasets import longmemeval                       # noqa: E402
from memeval.scoring import contains                           # noqa: E402

folder, oracle, out = sys.argv[1:4]
files = {c: os.path.join(folder, f"answers_{c}.jsonl") for c in ("invalidated", "store_both")}
A = {c: {r["question_id"]: r for r in map(json.loads, open(f, encoding="utf-8"))} for c, f in files.items()}
their = {r["question_id"]: r["class"] for r in csv.DictReader(open(os.path.join(folder, "question_classes.csv"), encoding="utf-8"))}
Q = {q.qid: q for q in longmemeval(oracle)[1]}
rng = np.random.default_rng(20261224)


def mean(v):
    v = np.array(v, float)
    m = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
    return {"value": round(float(v.mean()), 4), "ci": [round(float(np.quantile(m, u)), 4) for u in (0.025, 0.975)], "n": len(v)}


said = lambda i, c, values: any(contains(A[c][i]["reader_answer"], v) for v in values)                      # noqa: E731
ok = {c: {i: bool(r["correct"]) for i, r in A[c].items()} for c in A}
new = {c: {i: said(i, c, Q[i].gold_aliases) for i in their if Q[i].gold_aliases} for c in A}
K = {i: kind(Q[i]) for i in their}
changed, earlier = [i for i in K if K[i] == "changed" and Q[i].outdated_values], [i for i in K if K[i] == "earlier"]
R = {"source": "github.com/mnemoverse/merge-accountability 7f575c1799", "sha256": {c: hashlib.sha256(open(f, "rb").read()).hexdigest() for c, f in files.items()},
     "order": "newer session first, older session last, both dated",
     "b, their 61 current-value questions, their verdict": mean([ok["invalidated"][i] - ok["store_both"][i] for i in their if their[i] == "current-value"]),
     "b, our changed questions, their verdict": mean([ok["invalidated"][i] - ok["store_both"][i] for i in changed]),
     "b, our changed questions, value match": mean([new["invalidated"][i] - new["store_both"][i] for i in changed]),
     "right with the newer session alone": mean([ok["invalidated"][i] for i in changed]),
     "both shown: answer gives the outdated value only": mean([said(i, "store_both", Q[i].outdated_values) and not new["store_both"][i] for i in changed]),
     "c, their look-back questions with an answer, their verdict": mean([ok["store_both"][i] - ok["invalidated"][i] for i in their if their[i] == "lookback" and Q[i].answerable]),
     "c, questions that ask for the earlier value, their verdict": mean([ok["store_both"][i] - ok["invalidated"][i] for i in earlier]),
     "value match equals their verdict": [sum(new[c][i] == ok[c][i] for c in A for i in new[c]), sum(len(new[c]) for c in A)],
     "disagreements": [[i, c, A[c][i]["reader_answer"][:120], ok[c][i]] for c in A for i in new[c] if new[c][i] != ok[c][i]]}
json.dump(R, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))
