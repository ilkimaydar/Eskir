"""MEM-21c: does a small model that decides on arrival close facts that go on? Pairs of successive facts of Wikidata with known ends, many properties, no
filter (pairs_for_the_model.tsv of the data step). The model sees two dated sentences and never an end. Prompts of the study, word for word.
Usage: python3 run_pairs.py MODEL BITS MINUTES PAIRS_PER_PROPERTY_AND_TRUTH"""
import collections, csv, hashlib, json, os, re, sys, time
import numpy as np
from lmcore import LM
from qtime.judge import ONE_VALUE, Pair, fact_kind_messages, letter, messages

MODEL, BITS, MINUTES, MOST = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); os.makedirs("out", exist_ok=True)
SEEN = {"P35", "P6", "P286", "P488", "P127", "P102", "P69", "P108", "P54", "P39"}                     # the ten relations whose rates the design step had read
NOT_FACTS = re.compile(r"\b(ID|id|code|codes|number|ISSN|URL|image|geoshape|call sign|subtitle)\b")      # register numbers and files are no facts that somebody tells; "number of seats" stays
h = lambda *x: hashlib.sha256(("pairs 20261224|" + "|".join(x)).encode()).hexdigest()                 # noqa: E731
say = lambda *a: print(*a, flush=True)                                                               # noqa: E731
raw = list(csv.DictReader(open("pairs_for_the_model.tsv", encoding="utf-8"), delimiter="\t", quoting=3))
named = lambda v: bool(v.strip()) and not re.fullmatch(r"Q\d+|https?://.*", v.strip()) and len(v) <= 120   # noqa: E731
use = [r for r in raw if (not NOT_FACTS.search(r["label"]) or r["label"].startswith("number of seats")) and named(r["old_value"]) and named(r["new_value"]) and r["old_begins"] < r["new_begins"] and r["old_value"] != r["new_value"]]
G = collections.defaultdict(list)
for r in use: G[r["property"], r["truth"] == "still true"].append(r)
take = []
for (p, on), v in sorted(G.items()):
    v.sort(key=lambda r: h(p, r["subject"], r["old_value"], r["new_value"], r["new_begins"])); total = int(v[0]["pairs_still_true_in_the_sample"]) if on else int(v[0]["pairs_in_the_sample"]) - int(v[0]["pairs_still_true_in_the_sample"])
    for i, r in enumerate(v[:MOST]): take.append({**r, "on": on, "w": total / len(v[:MOST]), "turn": (i + .5) / len(v[:MOST])})     # weight: pairs of this kind in the data step's sample per drawn pair
both = {p for p in {r["property"] for r in take}}; take.sort(key=lambda r: (r["turn"], h(r["property"], r["subject"])))
say(len(raw), "pairs in the file,", len(use), "usable,", len(take), "drawn from", len(both), "properties; goes on:", sum(r["on"] for r in take))
def pair(r): f = lambda v: f"user: The {r['label']} of Norwell is {v.strip().rstrip('.')}."; return Pair(f(r["old_value"]), r["old_begins"], f(r["new_value"]), r["new_begins"])
say("--- example\n" + messages(pair(take[0]))[0]["content"].split("\n\n", 1)[1])
lm = LM(MODEL, BITS, MINUTES); out = lm.out
for a in range(0, len(take), 40): lm.block([dict(id=f"{i}|arrive", mode="odds", prompt=messages(pair(r))[0]["content"]) for i, r in enumerate(take[a:a + 40], a)])
for a in range(0, len(take), 40): lm.block([dict(id=f"{i}|kind", prompt=fact_kind_messages(pair(r))[0]["content"], max_new=4) for i, r in enumerate(take[a:a + 40], a)])
R = [dict(r, odds=out[f"{i}|arrive"], kind=letter(out[f"{i}|kind"])) for i, r in enumerate(take) if f"{i}|kind" in out]; say("read", len(R), "of", len(take), lm.stat())
RULE = {"close always": lambda r: True, "the model says outdated": lambda r: r["odds"] > 0, "the model names a kind with one value": lambda r: r["kind"] in ONE_VALUE, "both": lambda r: r["odds"] > 0 and r["kind"] in ONE_VALUE, "editors declare one value": lambda r: bool(r["declared"].strip())}
rng = np.random.default_rng(20261224)


def closings(S, f):
    """every property counts once. wrong: share of the closings whose older fact goes on; kept: share of the right closings of "close always" that the rule makes too"""
    P = sorted({r["property"] for r in S}); M = np.zeros((len(P), 4))
    for r in S:
        i = P.index(r["property"]); c = f(r); M[i] += (r["w"] * (c and r["on"]), r["w"] * (c and not r["on"]), r["w"] * r["on"], r["w"] * (not r["on"]))
    M /= M[:, 2:].sum(1, keepdims=True); g = lambda t: np.stack([t[..., 0] / np.maximum(t[..., 0] + t[..., 1], 1e-12), t[..., 1] / np.maximum(t[..., 3], 1e-12)], -1)      # noqa: E731
    B = g(M[rng.integers(0, len(P), (10000, len(P)))].sum(1)); one = g(M.sum(0)); return {n: [round(float(one[k]), 4), *[round(float(v), 4) for v in np.quantile(B[:, k], [.025, .975])]] for k, n in enumerate(("wrong", "kept"))}


def rank(a): return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)


def by_property(S):
    """per property: weighted share that goes on, and weighted share that the model marks"""
    o = {}
    for p in sorted({r["property"] for r in S}):
        v = [r for r in S if r["property"] == p]; w = sum(r["w"] for r in v); o[p] = {"label": v[0]["label"], "pairs": len(v), "goes on": round(sum(r["w"] * r["on"] for r in v) / w, 4), "marked": round(sum(r["w"] * (r["odds"] > 0) for r in v) / w, 4)}
        a, b = [r["odds"] for r in v if not r["on"]], [r["odds"] for r in v if r["on"]]
        if len(a) >= 5 and len(b) >= 5: o[p]["ended pairs score higher"] = round(float(np.mean([(x > y) + .5 * (x == y) for x in a for y in b])), 4)
    return o


REP = {}
for name, S in (("all properties", R), ("without the ten relations known before", [r for r in R if r["property"] not in SEEN])):
    T = by_property(S); x, y = np.array([v["goes on"] for v in T.values()]), np.array([v["marked"] for v in T.values()]); auc = [v["ended pairs score higher"] for v in T.values() if "ended pairs score higher" in v]
    REP[name] = {"properties": len(T), "pairs": len(S), "rules": {n: closings(S, f) for n, f in RULE.items()}, "rank correlation over properties, share that goes on against share marked": round(float(np.corrcoef(rank(x), rank(y))[0, 1]), 3), "inside a property, chance that an ended pair scores higher, mean": [round(float(np.mean(auc)), 4), len(auc)] if auc else None}
    say(name, json.dumps(REP[name]))
json.dump({"name": "MEM-21c_pairs", "lm": lm.stat(), "report": REP, "by property": by_property(R), "code": {n: hashlib.sha256(open(n, "rb").read()).hexdigest()[:16] for n in ("run_pairs.py", "lmcore.py", "qtime/judge.py", "pairs_for_the_model.tsv")}}, open("out/result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open("out/rows.tsv", "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, ["property", "label", "declared", "subject", "truth", "classes", "w", "odds", "kind"], delimiter="\t", extrasaction="ignore"); w.writeheader(); w.writerows(R)
