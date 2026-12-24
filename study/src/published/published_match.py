"""How far a value match can stand in for a judge, on answers that others published (no model runs here).
Source: github.com/crajah/post-graph-rag, commit 27cc51ebff, Apache-2.0, evaluation/longmemeval/reader_sweep_{nolimit,validity}.json:
LongMemEval (small file), four readers over one graph memory, long answers in prose, verdict of a panel of three models. Used are the
205 questions of the main study that can be matched (55 now, 10 past, 140 other), one answer per reader and file.
Usage: python3 -B published_match.py <folder with the two files> <longmemeval_oracle.json> <out.json>"""
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "reading")]
from memeval.datasets import _labels, longmemeval               # noqa: E402
from memeval.scoring import names_other                         # noqa: E402
from qtime import sets                                          # noqa: E402

folder, oracle, out = sys.argv[1:4]
D, Q = longmemeval(oracle)
ts = sets.longmemeval_set(D, Q, {k: v["kind"] for k, v in _labels(None).items()})
q = {x.qid: x for x in ts.Q if x.qid not in ts.made}
n, sha = defaultdict(Counter), {}
for f in ("nolimit", "validity"):
    p = os.path.join(folder, f"reader_sweep_{f}.json")
    raw = open(p, "rb").read()
    sha[f] = hashlib.sha256(raw).hexdigest()
    for i in json.loads(raw)["instances"]:
        if i["question_id"] in q:
            x = q[i["question_id"]]
            for arm, a in i["arms"].items():
                r = a["runs"][0]
                m, o = ts.right(x, r["answer"]), names_other(r["answer"], x)
                for key in ("all answers", f"reader {arm.split('/')[-1]}", f"kind {ts.kind[x.qid]}", "names the other value too" if m and o else "names one value or none"):
                    n[key][bool(m), bool(r["judge"])] += 1
R = {"source": "github.com/crajah/post-graph-rag 27cc51ebff", "sha256": sha, "rows": {}}
for k, c in sorted(n.items()):
    t = sum(c.values())
    R["rows"][k] = {"answers": t, "agree": round((c[True, True] + c[False, False]) / t, 4), "match yes, panel yes": c[True, True], "match yes, panel no": c[True, False], "match no, panel yes": c[False, True], "match no, panel no": c[False, False]}
    print(f"{k:42s}", R["rows"][k])
json.dump(R, open(out, "w", encoding="utf-8"), indent=1)
