"""MEM-53: the 30 candidates of EVERY drawn question of ValidMem and Memora, also of those that the runs MEM-S2, S3a, S3b and MEM-51 left out because the list of all notes does not
show the needed note (or, for a present question, no outdated note next to it). No language model runs here. Counted after the runs with a reading model:
for how many of the left-out questions does the needed note enter the list of ten once the outdated notes are hidden?
Data, draw, vectors, ranking, labels and lists come from the programs of the runs (loaders, memeval, qtime in this folder), settings as in run_dialogues.py.
Written for each question: the rows of the candidates in the store (to be compared with the stored rows of MEM-51), tokens and a mark of every printed line, the places of the needed and the
outdated notes, the places shown with all notes, without the outdated notes, and what both lists hold; for the left-out questions also the texts of the labelled notes and the place of the needed one among 200.
Usage, in this folder: python3 list_room.py            MEM53_TRY=<n>: n questions of each kind with a stand-in for the embedding, a test of the program only"""
import collections, hashlib, json, os, time
import numpy as np
import loaders as L
from memeval.answer import day, line
from memeval.embed import Cached, HashEmbedder, OnnxMiniLM
from memeval.text import count_tokens
from qtime import experiment as X, items as I, sets, study

CAND, DEPTH, TESTS, SHOW, BUDGET, FAR = 30, 20, 3, 10, 1500, 200
DRAW = {"validmem": {"now": 193, "past": 150, "other": 42}, "memora": {"now": 150, "past": 150, "other": 60}}
TRY = int(os.environ.get("MEM53_TRY", "0"))
T0 = time.time()
os.makedirs("out", exist_ok=True)
def say(*a): print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


RES = {"name": "MEM-53_room", "settings": {"candidates": CAND, "depth": DEPTH, "shown": SHOW, "budget": BUDGET, "place of the needed note looked for among": FAR, "draw": DRAW}, "sets": {}}
emb = Cached(HashEmbedder(256)) if TRY else Cached(OnnxMiniLM())
for name in ("validmem", "memora"):
    if name == "validmem":
        ts = sets.validmem_set(L.parse_validmem(L.load_json(L.fetch("validmem", os.environ.get("MEM53_DATA")))))
    else:
        ts = sets.memora_set(L.parse_memora(L.fetch("memora", os.environ.get("MEM53_DATA")), periods=("monthly", "quarterly")), L.memora_asof_questions)
    grown = {q.qid for q in ts.Q if q.qid in ts.made and sets.grows_with_calendar(q.text, [*q.gold_aliases, q.gold, *q.future_values])}
    pick = []
    for k, n in DRAW[name].items():                                        # the draw of run_dialogues.py, word for word
        v = I.order_by_hash([q for q in ts.Q if ts.kind[q.qid] == k and q.qid not in grown], lambda q: q.qid, "cpu draw")
        v.sort(key=lambda q: q.qid in ts.made)
        if ts.unit == "person":
            by = collections.defaultdict(list)
            for q in v:
                by[q.cluster].append(q)
            v = [w[i] for i in range(max(map(len, by.values()), default=0)) for _, w in sorted(by.items()) if i < len(w)]
        pick += v[:n][:TRY or None]
    ts.Q = pick
    ts.D = {q.did: ts.D[q.did] for q in pick}
    cases = X.candidates(ts, emb, CAND, DEPTH, TESTS, log=say, labelled_only=True)
    plain = {c.q.qid: study.context(c, set(), SHOW, BUDGET) for c in cases}
    pop = X.population(ts, cases, plain)
    far = {c.q.qid: c for c in study.make_cases(ts.D, [c.q for c in cases if c.q.qid not in pop], emb, k=FAR, depth=1, near=1, partners=1, speakers=ts.speakers, labelled_only=True, log=say)[0]}
    rows = []
    for c in cases:
        q, k = c.q, ts.kind[c.q.qid]
        need, old = c.groups(), c.groups("superseded")
        hide = {i for g in old for i in g} - {i for g in need for i in g}
        without = study.context(c, hide, SHOW, BUDGET)
        x = {"qid": q.qid, "kind": k, "made": q.qid in ts.made, "cluster": q.cluster, "size": c.size, "read": q.qid in pop, "question": q.text, "asked": day(q.asked_at), "value": q.gold,
             "rows": c.rows.tolist(), "days": [day(u.said_at) for u in c.units], "tokens": [count_tokens(line(u)) + 1 for u in c.units], "line": [hashlib.sha1(line(u).encode()).hexdigest()[:10] for u in c.units],
             "needed": need, "outdated": old, "labelled": {r: len(v) for r, v in c.labelled.items()}, "shown": study.shown(c, plain[q.qid]), "shown without outdated": study.shown(c, without),
             "holds": [bool(v) for v in study.state(c, plain[q.qid])], "holds without outdated": [bool(v) for v in study.state(c, without)]}
        if q.qid in far:
            f = far[q.qid]
            assert f.rows[:len(c.rows)].tolist() == c.rows.tolist(), q.qid
            x |= {"places among 200": {r: [f.rows.tolist().index(i) + 1 if i in f.rows else None for _, i, _ in c.labelled[r]] for r in ("current", "superseded")},
                  "texts": {r: [[day(m.said_at), m.text[:300]] for _, _, m in c.labelled[r]] for r in ("current", "superseded")}}
        rows.append(x)
    json.dump(rows, open(f"out/room_{name}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    out = [x for x in rows if not x["read"]]
    RES["sets"][name] = {"drawn": dict(collections.Counter(x["kind"] for x in rows)), "read": dict(collections.Counter(x["kind"] for x in rows if x["read"])), "left out": dict(collections.Counter(x["kind"] for x in out)),
                         "left out, needed note not in the list": dict(collections.Counter(x["kind"] for x in out if not x["holds"][0])),
                         "needed note among the 30 candidates": dict(collections.Counter(x["kind"] for x in out if not x["holds"][0] and any(x["needed"]))),
                         "needed note enters once the outdated notes are hidden": dict(collections.Counter(x["kind"] for x in out if not x["holds"][0] and x["holds without outdated"][0]))}
    say(name, json.dumps(RES["sets"][name]))
RES["embedding"], RES["numpy"] = emb.name, np.__version__
RES["code"] = {n: hashlib.sha256(open(n, "rb").read()).hexdigest()[:16] for n in ("list_room.py", "loaders.py", "memeval/answer.py", "memeval/embed.py", "memeval/index.py", "memeval/scoring.py", "memeval/units.py", "qtime/study.py", "qtime/experiment.py", "qtime/sets.py", "qtime/items.py")}
json.dump(RES, open("out/result.json", "w", encoding="utf-8"), indent=1)
say("done")
