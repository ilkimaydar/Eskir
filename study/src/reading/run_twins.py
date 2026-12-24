"""MEM-25: controls on pairs of notes from real dialogues (LongMemEval-S, BEAM): does a small model use the dates, and does its pair test?
Twins: the same two notes with their dates exchanged, so the value of the other note is the right one. Three lists are read:
  T1  printed in order of time as in the study: with the dates the places of the two notes change as well
  O2, T2  every line keeps its place, only the two dates are the original or the exchanged ones, and no word about the order is said: a change is due to the dates alone
The pair test runs on the original pair, on the twin, on an unrelated pair (false alarm) and, with the question about the past, on the original pair.
Which pairs make sensible twins is decided by the labels of the data step and the texts, not by any answer. Usage: python3 run_twins.py MODEL BITS MINUTES PART/PARTS"""
import collections, csv, dataclasses, hashlib, json, os, re, sys, time
import numpy as np
import loaders as L
from lmcore import LM, STUB
from memeval.datasets import fetch, longmemeval
from memeval.embed import Cached, HashEmbedder, OnnxMiniLM
from memeval.scoring import contains
from qtime import items as I, study
from qtime.judge import Pair, messages

MODEL, BITS, MINUTES = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); K_, N_ = map(int, sys.argv[4].split("/"))
os.makedirs("out", exist_ok=True); T0 = time.time()
def say(*a): print(f"[{(time.time() - T0) / 60:.1f} min]", *a, flush=True)


# the items of MEM-01r1, made by the same functions in the same order
D, Q = longmemeval(os.environ.get("MEM27_LME") or fetch("longmemeval_s_cleaned.json", "work"))
QP = [q for q in Q if study.kind_of(q) == "present"]
emb = Cached(HashEmbedder(256)) if STUB else Cached(OnnxMiniLM())
cases, _ = study.make_cases({q.did: D[q.did] for q in QP}, QP, emb, k=30, depth=10, speakers=("user",), labelled_only=True, log=say)
SETS = {"LongMemEval": I.order_by_hash(I.from_longmemeval(cases), lambda x: x.iid, "lme")}
PAST = {x.iid.rsplit("@", 1)[0]: x for x in I.about_the_past(SETS["LongMemEval"])}


def beam():
    if os.environ.get("MEM01R_BEAM"):                                    # local test: files of the GitHub folder
        g = lambda i, f: json.load(open(f"{os.environ['MEM01R_BEAM']}/{i}_{f}", encoding="utf-8"))      # noqa: E731
        yield "100K", [{"conversation_id": str(i), "chat": g(i, "chat.json"), "probing_questions": g(i, "probing_questions.json")} for i in range(1, 21)]
    else:
        for tier in ("100k", "500k", "1m"):
            yield tier.upper(), L.read_parquet(L.fetch("beam_" + tier), columns=["conversation_id", "chat", "probing_questions"])


SETS["BEAM"] = I.order_by_hash([it for tier, rows in beam() for it in I.from_beam(L.parse_beam(rows, tier))], lambda x: x.iid, "beam")
LAB = {r["id"]: r for f in ("lme_pass1.tsv", "beam_pass1.tsv") for r in csv.DictReader(open(f, encoding="utf-8"), delimiter="\t")}
CUE = re.compile(r"\b(now|instead|chang\w+|switch\w+|mov(?:ed|ing)|updat\w+|no longer|actually|increas\w+|decreas\w+|reduc\w+|extend\w+|revis\w+|new|recently|just|already|finally|anymore|again|back)\b", re.I)


def says(it, text, vals): return bool(set(vals) & I.value_words(text)) if it.source == "BEAM" else any(contains(text, v) for v in vals)


def sensible(it):
    """why a pair is no twin, or "": a running total cannot fall; results keep their own dates; both values may hold; a text that names the other value tells the order itself"""
    r = LAB.get(it.iid, {})
    if r.get("kind") in ("F", "L"): return "kind " + r["kind"]
    if r.get("both") == "y" or r.get("asks") not in ("now",): return "both values, or no present question"
    return "names the other value" if says(it, it.needed.text, it.old) or says(it, it.outdated[-1].text, it.right) else ""


ITEMS = [v[i] for i in range(max(map(len, SETS.values()))) for v in SETS.values() if i < len(v)][K_ - 1::N_]
WHY = {it.iid: sensible(it) for it in ITEMS}; TW = [it for it in ITEMS if not WHY[it.iid]]
say({k: len(v) for k, v in SETS.items()}, "items; in this part", len(ITEMS), "| twins", len(TW), "| not used as twins:", dict(collections.Counter(v for v in WHY.values() if v)), "| newer note has a word of change:", sum(bool(CUE.search(it.needed.text)) for it in TW))


def named(it, answer):
    """which value an answer names: of the newer note, of the older one (in BEAM: any of its numbers that only it has), both or none. The same rule for both forms."""
    if it.source == "BEAM": v = I.value_words(answer); x, y = set(it.right) <= v, bool(v & (set(it.old) - set(it.right)))
    else: x, y = any(contains(answer, u) for u in it.right), any(contains(answer, u) for u in it.old)
    return "both" if x and y else "newer" if x else "older" if y else "none"


def swap(it, places=True):
    """the pair with exchanged dates; `places`: the notes change their places in the list as well"""
    n, o = it.needed, it.outdated[-1]
    a = dataclasses.replace(o, stamp=n.stamp, place=n.place if places else o.place); b = dataclasses.replace(n, stamp=o.stamp, place=o.place if places else n.place)
    return dataclasses.replace(it, needed=a, outdated=(b,), right=it.old, old=it.right)


def fixed(it):
    """the list in the order of the places, dates as the lines carry them, without a word about the order"""
    ls = sorted(I.lines_of(it, "both"), key=lambda x: x.place)
    u = I.HEAD["B"].format(mark="date on which it was said") + "\n\nMemories:\n" + "\n".join(f"[{x.stamp}] {x.text}" for x in ls) + "\n\n" + (f"Current date: {it.asked}\n" if it.asked else "")
    return u + f"Question: {it.question}\nReply with the answer only, in one short sentence."


def test(o, n, ask=None, asked=""): return messages(Pair(o.text, o.stamp, n.text, n.stamp, ask, asked or "the last day"))[0]["content"]


lm = LM(MODEL, BITS, MINUTES); out = lm.out
JOB = []
for it in ITEMS:                                                          # pair tests: arrival first, then with the question
    n, o, e = it.needed, it.outdated[-1], it.others[0] if it.others else None; s = swap(it)
    for w, q in (("arrive", None), ("ask", it.question)):
        JOB.append((w, dict(id=f"{it.iid}|{w}|pair", mode="odds", prompt=test(o, n, q, it.asked))))
        if e is not None: a, b = sorted((e, n), key=lambda x: x.place); JOB.append((w, dict(id=f"{it.iid}|{w}|unrelated", mode="odds", prompt=test(a, b, q, it.asked))))
        if not WHY[it.iid]: JOB.append((w, dict(id=f"{it.iid}|{w}|twin", mode="odds", prompt=test(s.outdated[0], s.needed, q, it.asked))))
    if it.source == "LongMemEval" and it.iid in PAST: JOB.append(("ask", dict(id=f"{it.iid}|ask|past", mode="odds", prompt=test(o, n, PAST[it.iid].question, it.asked))))
for w in ("arrive", "ask"):
    js = [j for x, j in JOB if x == w]
    for a in range(0, len(js), 40): lm.block(js[a:a + 40])
say("pair tests done:", len(out))
for it in TW:
    t1, t2 = swap(it), swap(it, places=False)
    if not lm.block([dict(id=f"{it.iid}|O1", prompt=I.prompt(it, "both", "A")[0]["content"], max_new=64), dict(id=f"{it.iid}|T1", prompt=I.prompt(t1, "both", "A")[0]["content"], max_new=64),
                     dict(id=f"{it.iid}|O2", prompt=fixed(it), max_new=64), dict(id=f"{it.iid}|T2", prompt=fixed(t2), max_new=64)]): say("time is up"); break
rng = np.random.default_rng(20261224)


def ci(v):
    v = np.asarray(v, float)
    if len(v) < 5: return {"n": len(v)}
    m = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); return {"n": len(v), "share": [round(float(x), 4) for x in (v.mean(), np.quantile(m, .025), np.quantile(m, .975))]}


done = [it for it in TW if f"{it.iid}|T2" in out]; G = {}
for it in done: G[it.iid] = {c: named(it, out[f"{it.iid}|{c}"]) for c in ("O1", "T1", "O2", "T2")}
REP = {}
for name, v in (("all", done), ("LongMemEval", [x for x in done if x.source == "LongMemEval"]), ("BEAM", [x for x in done if x.source == "BEAM"]), ("newer note with a word of change", [x for x in done if CUE.search(x.needed.text)]), ("without", [x for x in done if not CUE.search(x.needed.text)])):
    r = lambda c: [float(G[x.iid][c] == ("newer" if c[0] == "O" else "older")) for x in v]      # noqa: E731  (in the twin the text of the older note carries the later date)
    REP[name] = {"in order of time, original": ci(r("O1")), "in order of time, dates exchanged": ci(r("T1")), "right on both": ci([a * b for a, b in zip(r("O1"), r("T1"))]), "places kept, original": ci(r("O2")), "places kept, dates exchanged": ci(r("T2")), "places kept, right on both": ci([a * b for a, b in zip(r("O2"), r("T2"))]),
                 "same value named on both, in order of time": ci([float(G[x.iid]["O1"] == G[x.iid]["T1"] in ("newer", "older")) for x in v]), "same value named on both, places kept": ci([float(G[x.iid]["O2"] == G[x.iid]["T2"] in ("newer", "older")) for x in v])}
    say(name, REP[name])
TEST = {w: {k: ci([float(out[f"{it.iid}|{w}|{k}"] > 0) for it in ITEMS if f"{it.iid}|{w}|{k}" in out]) for k in ("pair", "twin", "unrelated", "past")} for w in ("arrive", "ask")}
for w in TEST: say("pair test,", w, "| says outdated:", TEST[w])
json.dump(out, open("out/answers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
json.dump({it.iid: {"set": it.source, "why no twin": WHY[it.iid], "kind": LAB.get(it.iid, {}).get("kind"), "word of change": bool(CUE.search(it.needed.text)), "grades": G.get(it.iid)} for it in ITEMS}, open("out/items.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump({"name": "MEM-25_twins", "part": [K_, N_], "lm": lm.stat(), "items": len(ITEMS), "twins": len(TW), "read": len(done), "reading": REP, "pair test says outdated": TEST, "code": {n: hashlib.sha256(open(n, "rb").read()).hexdigest()[:16] for n in ("run_twins.py", "lmcore.py", "qtime/items.py", "qtime/judge.py")}}, open("out/result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
say("answers", len(out), lm.stat())
