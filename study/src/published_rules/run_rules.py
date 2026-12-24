"""Published memory rules on the histories of LongMemEval: which rule hides an outdated note, and which hides a note that is still needed.

The cells of the run MEM-18 as one program; only the first cell (folders) and the last two (they printed packed pieces) were changed. The rules of eight systems are rebuilt in
memeval/methods, their prompts stand in memeval/prompts (SOURCES.md names repository, commit and licence of each). No language model answers here.
Usage: python3 run_rules.py      needs torch and sentence-transformers and about two hours on 8 processors; result in out/result.json (key rates: Table of the published rules)
MEMEVAL_STUB=1 runs the same steps with a made-up embedding on the small file of LongMemEval, to test the program."""
# Settings and machine
import os, sys, time, json, subprocess, platform, gc
T0 = time.time()
STUB = os.environ.get("MEMEVAL_STUB", "") != ""
CODE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("MEMEVAL_WORK", os.path.abspath("rules_work"))
DATA = os.environ.get("MEMEVAL_DATA", os.path.abspath("mem_data"))
os.makedirs(WORK, exist_ok=True); os.makedirs(DATA, exist_ok=True)
THREADS = int(os.environ.get("MEMEVAL_THREADS", max(2, min(8, (os.cpu_count() or 2) // 2))))
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = str(THREADS)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
def minutes(): return (time.time() - T0) / 60
from importlib.metadata import version, PackageNotFoundError
if not STUB:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "convmemory==0.6.0"], capture_output=True, text=True); print(r.stderr[-300:])
ENV = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "python": platform.python_version(), "cpus": os.cpu_count(), "threads": THREADS, "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)}
for p in ("torch", "transformers", "sentence-transformers", "numpy", "convmemory"):
    try: ENV[p] = version(p)
    except PackageNotFoundError: ENV[p] = "missing"
print(json.dumps(ENV, indent=1))
# The questions of the main study, and the published facts for their histories
sys.path[:0] = [CODE, CODE + "/plugins"]
from collections import Counter
from memeval.datasets import fetch, longmemeval, _labels
from memeval.published_facts import PublishedFacts, PublishedTypes, as_published, fetch_stores
from memeval.schema import check
from qtime import experiment, study, sets as QS
name = "longmemeval_oracle.json" if STUB else "longmemeval_s_cleaned.json"
path = fetch(name, DATA)
data = json.load(open(path, encoding="utf-8")); D, Q = longmemeval(data)
TS = QS.longmemeval_set(D, Q, {k: v["kind"] for k, v in _labels(None).items()})
OF = lambda k: [q for q in TS.Q if TS.kind[q.qid] == k and (k != "other" or q.qtype != "single-session-assistant")]
USED = {k: OF(k) for k in ("now", "past", "other")}
print({k: len(v) for k, v in USED.items()}, TS.counts()); print({k: check({x.did: D[x.did] for x in v}, v, lists=True, earlier=True) for k, v in USED.items()})
dids = list(dict.fromkeys(q.did for v in USED.values() for q in v))
STORES = json.load(open(os.environ["MEMEVAL_STORES"])) if STUB else fetch_stores(dids, WORK + "/fr_stores.json.gz")
FACTS = PublishedFacts(D, [x for x in data if x["question_id"] in set(dids)], STORES)
del data; gc.collect()
KEYS = PublishedTypes(FACTS)
print("published facts:", dict(FACTS.count), "| histories without a store:", sum(d not in STORES for d in dids), "|", round(minutes(), 1), "minutes")
assert FACTS.count["facts whose day is not the day of the session"] < 0.02 * max(1, FACTS.count["facts"]), "stores and histories do not fit together"
# Embedding model and the published cross-encoder
from memeval.bench import Bench, EvalSet, pieces
from memeval.embed import Cached, HashEmbedder, SentenceTransformerEmbedder
from memeval.extract import load_prompts, prompts_hash
from memeval.methods.asktime import ConvMemoryScorer
PROMPTS = load_prompts()
if STUB:
    emb, scorer = Cached(HashEmbedder()), lambda pairs: [0.1] * len(pairs)
else:
    import torch; torch.set_num_threads(THREADS)
    emb = Cached(SentenceTransformerEmbedder("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", "Represent this sentence for searching relevant passages: ", batch=32, device="cpu"))
    try: scorer = ConvMemoryScorer(device="cpu", batch=64)
    except Exception as e: scorer = None; print("ConvMemory v3 is left out:", repr(e)[-400:])
print(emb.name, "|", getattr(scorer, "name", scorer), "|", round(minutes(), 1), "minutes")
class NoModel:
    """Fortunate Recall asks a model for the category of the question; here nobody answers and the category stays open."""
    name = "none"; stat = {"calls": 0, "cached": 0, "tok_in": 0, "tok_out": 0, "seconds": 0.0, "cut": 0}
    def chat(self, m, max_new=0): return ["" for _ in m]
B = Bench(emb, PROMPTS, log=lambda s: print(f"[{minutes():6.1f} min] {s}", flush=True), minutes=170, t0=T0)
# Contexts on published facts: same facts, same keys, different rules
CUT = {"10 memories": (10, 1500)}
part = lambda q: {x.did: D[x.did] for x in q}
G = lambda label, **kw: {"name": "invalidate_graphiti", "label": label, **kw}
FR = {"name": "typed_fortunate", "dedup": False, "label": "typed_fortunate"}
ON_FACTS = ["hybrid@fact", "mem0_2026", "keyed_supersession", "listed_graphrag", "overwrite_mem0", "invalidate_graphiti", G("graphiti, dates", asof="valid"), FR, {**FR, "router": "words", "label": "typed_fortunate, word list"}]
DATED = ["hybrid@fact+known", {"name": "keyed_supersession", "asof": True, "label": "keyed_supersession, as of"}, G("graphiti, four dates", asof="bitemporal")]
have = lambda qs: [q for q in qs if q.did in STORES]
for k, qs in USED.items():
    v = have(qs)
    if v: B.contexts(EvalSet(k + ", facts", part(v), v, [("", KEYS, ON_FACTS + (DATED if k == "past" else []))], cuts=CUT, speakers=TS.speakers), NoModel(), FACTS, None, [as_published])
# our version of the rule of Fortunate Recall against the decisions stored by its authors, fact by fact
from memeval.methods import Shared, build
from memeval.methods.updates import ingest_many
SAME = Counter()
for d in dids:
    if d not in STORES: continue
    m = build({"name": "typed_fortunate", "dedup": False}, Shared(emb, facts_of=FACTS, conflicts=KEYS)); ingest_many([m], [D[d].sessions], KEYS)
    e = [(x.known_to is None, bool(FACTS.entry(x)["active"])) for x in m.items]
    SAME.update(facts=len(e), off_original=sum(not b for _, b in e), off_ours=sum(not a for a, _ in e), equal=sum(a == b for a, b in e), stores=1, stores_all_equal=all(a == b for a, b in e))
print("rule of Fortunate Recall, ours against the stored decisions:", dict(SAME))
# Contexts on raw user notes
RAW = ["hybrid", "none", "last_k", "dense", "bm25", "recency_langchain", "recency_genagents", "forget_memorybank", "newest_first"]
if scorer:                                                        # one question first: the cross-encoder is left out if it needs more than 20 minutes
    q = USED["now"][:1]; t = time.time(); B1 = Bench(emb, PROMPTS, log=lambda s: None)
    B1.contexts(EvalSet("one", part(q), q, [("", None, ["validity_convmemory"])], cuts=CUT, speakers=TS.speakers), None, None, scorer)
    need = (time.time() - t) * sum(map(len, USED.values())) / 60; print("cross-encoder, estimate:", round(need, 1), "minutes")
    if need > 20: scorer = None
if scorer: RAW.append("validity_convmemory")
for k, qs in USED.items():
    B.contexts(EvalSet(k, part(qs), qs, [("", None, RAW + ["oracle"] + (["hybrid_label_filter"] if k != "other" else []))], cuts=CUT, speakers=TS.speakers), None, None, scorer)
# the plain row has to be row P of the main study, and its rule says which questions count
LINK = {}
for k, qs in USED.items():
    cases, _ = study.make_cases(D, qs, emb, k=30, depth=20, near=3, partners=3, speakers=TS.speakers, log=print)
    P = {c.q.qid: study.context(c, set(), 10, 1500) for c in cases}
    LINK[k] = {"contexts equal to row P": [sum(P[q.qid].text == B.C[k]["hybrid | 10 memories"][q.qid].text for q in qs), len(qs)], "questions that count": sorted(experiment.population(TS, cases, P))}
    print(k, LINK[k]["contexts equal to row P"], "| questions that count:", len(LINK[k]["questions that count"]), "of", len(qs))
print(round(minutes(), 1), "minutes")
# Rates from labels alone: base = plain list of the same material; questions whose base context shows the needed notes (now: beside an outdated one)
from memeval.scoring import context_flags
FLAG = {n: {m[:-14]: {q.qid: context_flags(q, by[q.qid], B.R[n].ev[q.qid]) for q in s.Q} for m, by in B.C[n].items()} for n, s in B.S.items()}
RATES = {}
for group, tail, base in (("raw notes", "", "hybrid"), ("published facts", ", facts", "hybrid@fact")):
    ids = {k: [i for i, f in FLAG[k + tail][base].items() if f["all_current"] and (k != "now" or f["has_superseded"])] for k in USED if k + tail in FLAG}
    print("\n" + group, "| questions that count:", {k: len(v) for k, v in ids.items()})
    print("  %-48s %14s %14s %14s %14s" % ("share of questions, percent", "p1 old gone", "p2 new gone", "p3 needed gone", "p4 needed gone"))
    for m in FLAG["now" + tail]:
        f = lambda k, g: round(sum(g(FLAG[k + tail][m][i]) for i in ids[k]) / max(1, len(ids[k])), 4) if k in ids and m in FLAG[k + tail] else None
        r = RATES[f"{group} | {m}"] = {"p1": f("now", lambda x: x["all_current"] and not x["has_superseded"]), "p2": f("now", lambda x: not x["all_current"]), "p3": f("past", lambda x: not x["all_current"]), "p4": f("other", lambda x: not x["all_current"])}
        print("  %-48s %14s %14s %14s %14s" % (m, *("-" if v is None else "%.1f" % (100 * v) for v in r.values())))
print("\nshown at all, before anything counts [needed, outdated]:")
for n in FLAG:
    b = "hybrid@fact" if n.endswith("facts") else "hybrid"
    print("  %-14s" % n, len(FLAG[n][b]), "questions, needed shown", sum(f["all_current"] for f in FLAG[n][b].values()), "outdated shown", sum(f["has_superseded"] for f in FLAG[n][b].values()))
# Flags and places of all rows
import gzip
OUT = os.environ.get("OUT", "out")
os.makedirs(OUT, exist_ok=True)
with gzip.open(OUT + "/labels.json.gz", "wt", encoding="utf-8") as f: json.dump(B.pack(), f, default=str)
json.dump({"name": "published_rules", "stub": STUB, "env": ENV, "prompts": prompts_hash(PROMPTS), "embedding": emb.name, "scorer": getattr(scorer, "name", None),
    "questions": {k: len(v) for k, v in USED.items()}, "facts": dict(FACTS.count), "stores": len(STORES), "rule_check": dict(SAME), "link": LINK, "rates": RATES, "cost": B.cost, "minutes": round(minutes(), 1)}, open(OUT + "/result.json", "w"), default=str, indent=1)
print("written:", OUT + "/result.json")
