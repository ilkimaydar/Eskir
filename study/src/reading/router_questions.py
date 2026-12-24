"""MEM-R1: the questions that were already read, with the day on which each is asked, as the test of the study prints it ("Question (asked on DATE): ...").
Real histories: MEM-S1 (Qwen3-1.7B, 75) and MEM-S4 (Qwen3-4B, 60), texts by facts_read.question, day = x["u"], a month. Dialogues: MEM-S2 (ValidMem, 40), MEM-S3a and S3b (Memora, 44), texts and days from the sources
through the frozen loaders, day = memeval.answer.day(q.asked_at). `before`: the score of the router that the run stored. No answer is read here.
Usage: python3 router_questions.py <folder for the two sources, which are fetched> <new questions.json>"""
import collections
import gzip
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "src", "facts")]
import facts_read as X                                                     # noqa: E402
import loaders as L                                                        # noqa: E402
from memeval.answer import day                                             # noqa: E402
from qtime import sets                                                     # noqa: E402


def stored(run, name):
    """a file of a run as it is kept in this package, packed or not"""
    p = os.path.join(ROOT, "results", "reading", "MEM-" + run, name + ".json")
    return json.load(open(p, encoding="utf-8") if os.path.isfile(p) else gzip.open(p + ".gz", "rt", encoding="utf-8"))


KIND = {"now": "present", "present": "present", "past": "past", "other": "other"}
src, dest = sys.argv[1:3]
out = {"qwen3-1.7b": [], "qwen3-4b": []}
for run in ("S1", "S4"):
    r, a, items = (stored(run, f) for f in ("result", "answers", "items"))
    for q in r["stamp"]["questions"]:                                       # the order of the run
        x = items[q]
        out[r["lm"]["model"]].append(dict(id=q, run=run, set="real histories", kind=KIND[x["kind"]], cluster=x["subject"], text=X.question(x), asked=x["u"], before=a[q + "|router"]))
where = {"S2": "validmem", "S3a": "memora", "S3b": "memora"}
for name in ("validmem", "memora"):
    ts = sets.validmem_set(L.parse_validmem(L.load_json(L.fetch("validmem", src)))) if name == "validmem" else sets.memora_set(L.parse_memora(L.fetch("memora", src), periods=("monthly", "quarterly")), L.memora_asof_questions)
    by = {q.qid: q for q in ts.Q}
    for run in [k for k, v in where.items() if v == name]:
        for i, c in stored(run, "cases")["cases"].items():
            q = by[i]; assert ts.kind[i] == c["kind"] and q.cluster == c["cluster"], i
            out["qwen3-1.7b"].append(dict(id=i, run=run, set=ts.name, kind=KIND[c["kind"]], cluster=c["cluster"], text=q.text, asked=day(q.asked_at), before=c["router"]))
with open(dest, "x", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=0)
print({m: dict(collections.Counter((q["set"], q["kind"]) for q in v)) for m, v in out.items()}, "| different texts", {m: len({q["text"] for q in v}) for m, v in out.items()}, "| sha256", hashlib.sha256(open(dest, "rb").read()).hexdigest()[:16])
