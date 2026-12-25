"""First step of the GPU job: the losses of a model on other sets, from the lists of MEM-01s (LongMemEval, its questions about the past, BEAM), by the rule of PLAN_SEALED.md: b, c1 and c0 are the mean of LongMemEval and
BEAM with equal weights, c comes from the past pairs without the questions whose old value grows with the calendar; dates shown, oldest first, never below 0; 48 new tokens.
Usage: python3 losses_big.py items <file>            on the processor: builds the items as MEM-01r1 did (its cell of items, with the frozen code) and stores them
       python3 losses_big.py <model> <bits> <minutes> <file> <losses.json>"""
import hashlib, json, os, pickle, sys, time

STUB = bool(os.environ.get("MEMEVAL_STUB"))
KNOWN = json.load(open("known_items.json")) if os.path.exists("known_items.json") else None       # ids of the items that MEM-01r1 and MEM-01s have read


def items(path):
    import loaders as L
    from memeval.datasets import fetch, longmemeval
    from memeval.embed import Cached, HashEmbedder, OnnxMiniLM
    from qtime import items as I, study
    D, Q = longmemeval(os.environ.get("MEM27_LME") or fetch("longmemeval_s_cleaned.json", "work"))
    QP = [q for q in Q if study.kind_of(q) == "present"]
    emb = Cached(HashEmbedder(256)) if STUB else Cached(OnnxMiniLM())
    cases, _ = study.make_cases({q.did: D[q.did] for q in QP}, QP, emb, k=30, depth=10, speakers=("user",), labelled_only=True)
    S = {"LongMemEval": I.order_by_hash(I.from_longmemeval(cases), lambda x: x.iid, "lme")}
    S["LongMemEval, past"] = I.about_the_past(S["LongMemEval"])
    if not STUB:
        rows = [(t.upper(), L.read_parquet(L.fetch("beam_" + t), columns=["conversation_id", "chat", "probing_questions"])) for t in ("100k", "500k", "1m")]
        S["BEAM"] = I.order_by_hash([it for tier, r in rows for it in I.from_beam(L.parse_beam(r, tier))], lambda x: x.iid, "beam")
    else:                                                               # local test: a stand-in for the second set
        import dataclasses
        S["BEAM"] = [dataclasses.replace(x, source="BEAM") for x in S["LongMemEval"][:20]]
    if KNOWN and not STUB:
        for n, v in S.items():
            print(n, len(v), "items; the same as in MEM-01s:", {x.iid for x in v} == set(KNOWN[n]), flush=True)
    pickle.dump(S, open(path + ".part", "wb")); os.replace(path + ".part", path)
    print("items written:", {n: len(v) for n, v in S.items()}, flush=True)


def main(model, bits, minutes, path, dest):
    import numpy as np
    from lmcore import LM
    from qtime import items as I
    from qtime.sets import grows_with_calendar
    few = int(os.environ.get("MEM50_FEW", "0"))                          # rehearsal with a tiny model: a few items of every set
    S = {n: v[:few] if few else v for n, v in pickle.load(open(path, "rb")).items()}; lm = LM(model, int(bits), float(minutes)); os.makedirs("out", exist_ok=True)
    want = lambda n: ("both", "outdated") if n.endswith(", past") else ("needed", "both", "outdated", "neither")      # noqa: E731
    key = lambda n, it, c: f"{n}|{it.iid}|{c}|A"                        # noqa: E731
    for n, v in S.items():
        for it in v:
            lm.block([dict(id=key(n, it, c), prompt=I.prompt(it, c, "A")[0]["content"], max_new=48) for c in want(n)])
    M = {key(n, it, c): [I.grade(it, lm.out[key(n, it, c)]), lm.out[key(n, it, c)]] for n, v in S.items() for it in v for c in want(n) if key(n, it, c) in lm.out}
    grown = {it.iid for it in S["LongMemEval, past"] if grows_with_calendar(it.question, [*it.right, *it.old])}
    ok = lambda n, it, c: float(M[key(n, it, c)][0] == "right")         # noqa: E731
    gap = lambda n, a, b, skip=(): [ok(n, it, a) - ok(n, it, b) for it in S[n] if it.iid not in skip and key(n, it, a) in M and key(n, it, b) in M]      # noqa: E731
    rng, rep, los = np.random.default_rng(20261224), {}, {}
    ci = lambda v: [round(float(x), 4) for x in np.quantile(np.array(v)[rng.integers(0, len(v), (10000, len(v)))].mean(1), (.025, .975))]      # noqa: E731
    for x, (a, b) in {"b": ("needed", "both"), "c1": ("both", "outdated"), "c0": ("needed", "neither")}.items():
        g = {n: gap(n, a, b) for n in ("LongMemEval", "BEAM")}
        rep[x] = {n: {"n": len(v), "value": round(float(np.mean(v)), 4), "interval": ci(v)} for n, v in g.items()}; los[x] = max(0.0, float(np.mean([np.mean(v) for v in g.values()])))
    v = gap("LongMemEval, past", "both", "outdated", grown); rep["c"] = {"n": len(v), "value": round(float(np.mean(v)), 4), "interval": ci(v), "left out, the old value grows with the calendar": sorted(grown)}; los["c"] = max(0.0, float(np.mean(v)))
    o = {model: {**{k: round(los[k], 4) for k in ("b", "c1", "c", "c0")}, "from": "first step of this job: lists of MEM-01s, 48 new tokens, sha256 of the marks " + hashlib.sha256(json.dumps(M, sort_keys=True).encode()).hexdigest()}}
    json.dump(o, open(dest, "w"), indent=1); json.dump({"name": "losses on other sets", "losses": o, "by set": rep, "lm": lm.stat(), "ended": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open("out/result.json", "w"), indent=1, default=str); json.dump(M, open("out/answers.json", "w"), ensure_ascii=False)
    print("losses", o, "\n", rep, "| answers at the limit", len(lm.full), flush=True)


if __name__ == "__main__":
    items(sys.argv[2]) if sys.argv[1] == "items" else main(*sys.argv[1:6])
