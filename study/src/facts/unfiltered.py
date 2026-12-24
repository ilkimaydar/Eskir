"""Job MEM-38: Table 2 without the filter of TempReason. The ten relations are read from Wikidata itself (as in MEM-35: public SPARQL service of
QLever, CC0, one request at a time), one question per fact with both dates is made in the way of TempReason (a month between begin and end), and the
rules that were fixed on half A (addendum 1) are applied unchanged. Counted for all keys and for the keys that TempReason would keep.
Usage: python3 unfiltered.py OUT"""
import collections, hashlib, json, lzma, math, os, re, sys, time
import numpy as np
import wd, tr, run

OUT = sys.argv[1]; SUBJECTS = 3000; STATEMENTS = 30000; NEVER = 99
LABELS = 'SELECT DISTINCT ?v ?l WHERE { ?s p:%(p)s ?st . ?st ps:%(p)s ?v . ?st pqv:P580 ?bn . ?v rdfs:label ?l . FILTER(LANG(?l) = "%(g)s") %(f)s }'
SORT = {}
def sort_of(x, y):
    k = (x["rel"], x["v"], y["v"])
    if k not in SORT: SORT[k] = tr.sort_of(x, y)
    return SORT[k]
ym = lambda d, p: f"{d[0]:04d}-{d[1] if p >= 10 else 1:02d}"
def pick(key, i, a, z):
    """the month of the question: uniform between begin and end, by a hash"""
    n = tr.months(a, z) + 1; k = int(hashlib.sha256(f"month {key} {i}".encode()).hexdigest()[:12], 16) % n; m = int(a[:4]) * 12 + int(a[5:7]) - 1 + k; return f"{m // 12:04d}-{m % 12 + 1:02d}"

def main():
    os.makedirs(OUT, exist_ok=True); res = {"start": wd.now()}; t0 = time.time(); wd.STATEMENTS = STATEMENTS
    for w in (0, 1, 2):
        wd.WAY["way"] = w; r = wd.ask('SELECT ?l WHERE { wd:P39 rdfs:label ?l . FILTER(LANG(?l) = "en") }', name="first question", tries=2)
        if r and r[0]["l"] == "position held": break
    else: json.dump({"error": "the service does not answer", "log": wd.LOG}, open(os.path.join(OUT, "result.json"), "w")); sys.exit(1)
    F, info = [], {}
    for p in tr.NAMES:
        n = int(wd.ask("SELECT (COUNT(?st) AS ?n) WHERE { ?s p:%s ?st . ?st pq:P580 ?b . ?st pq:P582 ?e . }" % p, name="count " + p)[0]["n"]); share, f = wd.sample(n); C = collections.Counter()
        rows = wd.ask(wd.VALUES % {"p": p, "f": f}, name="values " + p); lab = {x["v"]: x["l"] for x in wd.ask(LABELS % {"p": p, "f": f, "g": "en"}, name="labels " + p) or []}
        for x in wd.ask(LABELS % {"p": p, "f": f, "g": "mul"}, name="labels of all languages " + p) or []: lab.setdefault(x["v"], x["l"])
        by = collections.defaultdict(list)
        for s, v, b, bp, e, ep, gone, h in wd.facts(rows, C):
            if b[0] < 1: continue
            by[s].append(dict(key=(s, p), subject=s, rel=p, v=lab.get(v, v), a=ym(b, bp), z=ym(e, ep) if e else None))
        use = sorted((s for s, V in by.items() if len({f["v"] for f in V}) >= 2), key=lambda s: hashlib.sha256(("kinds subject 20261224" + s).encode()).hexdigest())[:SUBJECTS]
        for s in use: F += by[s]
        info[p] = {"statements with both dates": n, "share of the items read": share, "subjects": len(use), "facts": sum(len(by[s]) for s in use), "facts without an end": sum(f["z"] is None for s in use for f in by[s]), "values without an English name": sum(bool(re.match(r"^Q\d+$", str(f["v"]))) for s in use for f in by[s])}; print(p, info[p], round(time.time() - t0), "s", flush=True)
    res["sources"] = info; declared = sorted({x["q"] for x in wd.ask("SELECT ?q ?r WHERE { VALUES ?q { %s } VALUES ?t { wd:%s wd:%s } ?q p:P2302 ?c . ?c ps:P2302 ?t . ?c wikibase:rank ?r . }" % (" ".join("wd:" + r for r in tr.NAMES), wd.SINGLE, wd.BEST), name="declared") or [] if x["r"] != "DeprecatedRank"}); res["declared single-valued today"] = declared
    for f in F:
        if f["z"] and f["z"] < f["a"]: f["z"] = f["a"]                                              # both in one year, only the begin has a month
    K = collections.defaultdict(list)
    for f in F: K[f["key"]].append(f)
    for V in K.values(): V.sort(key=lambda f: (f["a"], f["z"] or "9999"))
    good = {k: run.disjoint([f for f in V if f["z"]]) >= 3 for k, V in K.items()}
    order_r, order_f = {r: i + 1 for i, r in enumerate(run.RATE)}, {k: i + 1 for i, k in enumerate(run.FINE)}; POL = run.policies(declared); names = list(POL); rows = []
    for key, V in K.items():
        full = [f for f in V if f["z"]]
        for i, own in enumerate(full):
            t = pick(key, i, own["a"], own["z"]); known = [x for x in V if x["a"] <= t]
            close = {id(x): [y for y in known if x["a"] < y["a"] < t and y["v"] != x["v"]] for x in known}; holds = {id(x): None if x["z"] is None else x["z"] >= t for x in known}; gold = {x["v"] for x in known if holds[id(x)]}; z = []
            for rule in POL.values():
                S = [x for x in known if not any(rule(x, y) for y in close[id(x)])]; ids = {id(x) for x in S}
                right = any(x["v"] in gold for x in S); old = any(holds[id(x)] is False for x in S); z += [right, all(id(x) in ids for x in known if holds[id(x)]), old, right and not old, id(own) not in ids]
            rk = {id(x): (min((order_r[y["rel"]] for y in close[id(x)]), default=NEVER), min((order_f[sort_of(x, y)] for y in close[id(x)]), default=NEVER), max((tr.months(y["a"], t) for y in close[id(x)]), default=-1)) for x in known}
            out = [rk[id(x)] for x in known if holds[id(x)] is False]; o = rk[id(own)]
            rows.append((key[0], key[1], good[key], any(v is None for v in holds.values()), *z, o[0], max((a[0] for a in out), default=0), o[1], max((a[1] for a in out), default=0), o[2], min((a[2] for a in out), default=10 ** 6)))
    base, m = 4, 5; p0 = base + m * len(names); nr, nf, D = len(run.RATE), len(run.FINE), run.DELAY; what = ("right", "all right", "outdated shown", "clean", "loses its own fact")
    def second(S):
        M = run.per([(r[0], 1, *r[base:p0]) for r in S]); f = lambda c: {f"{p} | {w}": c[1 + i * m + j] / c[0] for i, p in enumerate(names) for j, w in enumerate(what)}
        return {"questions": len(S), "subjects": len(M), "questions with a fact whose end is not given": sum(r[3] for r in S), **run.resample(M, f)}
    def mean(S):
        """every relation counts the same: mean of the ten shares, subjects resampled inside each relation"""
        B, P = 0, 0; per = [run.per([(r[0], 1, *r[base:p0]) for r in S if r[1] == p]) for p in run.RATE]; per = [M for M in per if len(M) >= 20]; rng = np.random.default_rng(5)
        for M in per:
            n = len(M); c = np.concatenate([np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(250)]).astype(float) @ M for _ in range(math.ceil(run.DRAWS / 250))]); B = B + c[:, 1:] / c[:, :1] / len(per); P = P + M[:, 1:].sum(0) / M[:, 0].sum() / len(per)
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0); d = lambda a, b, j: [round(float(P[a * m + j] - P[b * m + j]), 5), *[round(float(x), 5) for x in np.percentile(B[:, a * m + j] - B[:, b * m + j], [2.5, 97.5])]]; i = {p.split()[0]: k for k, p in enumerate(names)}
        return {"relations": len(per), **{f"{p} | {w}": [round(float(z[k * m + j]), 5) for z in (P, lo, hi)] for k, p in enumerate(names) for j, w in enumerate(what)}, "F15 minus S5 | loses its own fact": d(i["F15"], i["S5"], 4), "F15 minus S5 | outdated shown": d(i["F15"], i["S5"], 2)}
    def sweeps(S):
        M = run.per([(r[0], 1, *[r[p0] <= s for s in range(nr + 1)], *[r[p0 + 1] > s for s in range(nr + 1)], *[r[p0 + 2] <= s for s in range(nf + 1)], *[r[p0 + 3] > s for s in range(nf + 1)], *[r[p0 + 4] > d for d in D], *[r[p0 + 5] <= d for d in D]) for r in S])
        def f(c):
            cut = np.cumsum([1, nr + 1, nr + 1, nf + 1, nf + 1, len(D), len(D)]); lr, ur, lf, uf, ld, ud = (c[a:b] / c[0] for a, b in zip(cut, cut[1:])); o = {}
            at = lambda l, u, g: np.array([np.interp(-g, -u[:, j], l[:, j]) for j in range(l.shape[1])])
            for s in range(nr + 1): o[f"relation {s:02d} lost"], o[f"relation {s:02d} outdated"] = lr[s], ur[s]
            for s in range(nf + 1): o[f"finer {s:02d} lost"], o[f"finer {s:02d} outdated"] = lf[s], uf[s]
            for i, d in enumerate(D): o[f"after {d:03d} months lost"], o[f"after {d:03d} months outdated"] = ld[i], ud[i]
            for g in (.2, .3):
                x, y, w = at(lr, ur, g), at(lf, uf, g), at(ld[::-1], ud[::-1], g); r = lr[-1] * (ur[0] - g) / (ur[0] - ur[-1])
                o.update({f"lost at {g:.0%} outdated: {k}": v for k, v in {"relation": x, "finer kind": y, "waiting": w, "closing at random": r, "finer minus relation": y - x, "relation minus random": x - r, "waiting minus random": w - r}.items()})
            return o
        return run.resample(M, f)
    T = {}
    for tag, S in (("all keys", rows), ("keys that TempReason would keep", [r for r in rows if r[2]]), ("keys that it leaves out", [r for r in rows if not r[2]])):
        T[tag] = {"table 2": second(S), "mean of the relations": mean(S), "sweeps": sweeps(S), "per relation": {r: second([x for x in S if x[1] == r]) for r in run.RATE if any(x[1] == r for x in S)}}
    # equal weight for each relation: the mix of relations of TempReason (at most 2,000 subjects each) is not that of Wikidata
    P = collections.defaultdict(lambda: collections.Counter()); pairs = []
    for key, V in K.items():
        for i, x in enumerate(V):
            y = next((y for y in V[i + 1:] if y["a"] > x["a"] and y["v"] != x["v"]), None)
            if y is None or x["z"] is None: continue
            w = x["z"] > y["a"]; k = sort_of(x, y); pairs.append((key[0], key[1], good[key], k, w)); P[k]["pairs"] += 1; P[k]["still true"] += w; P[k]["pairs, keys that TempReason would keep"] += good[key]; P[k]["still true, keys that TempReason would keep"] += w and good[key]
    R3 = {}
    for k in run.FINE:
        for tag, S in (("all keys", [p for p in pairs if p[3] == k]), ("keys that TempReason would keep", [p for p in pairs if p[3] == k and p[2]])):
            if S: R3[f"{k} | {tag}"] = {"pairs": len(S), **run.resample(run.per([(p[0], 1, p[4]) for p in S]), lambda c: {"still true": run.div(c[1], c[0])})}
    res.update({"tables": T, "finer kinds": R3, "rules": names, "order": [list(run.RATE), list(run.FINE)], "requests": len(wd.LOG), "bytes": sum(x[4] for x in wd.LOG), "log": wd.LOG, "seconds": round(time.time() - t0), "end": wd.now(), "sha256": {n: hashlib.sha256(open(n, "rb").read()).hexdigest() for n in ("unfiltered.py", "run.py", "tr.py", "wd.py")}})
    json.dump(res, open(os.path.join(OUT, "result.json"), "w"), default=float)
    ix = {p.split()[0]: base + k * m for k, p in enumerate(names)}; head = ["subject", "relation", "kept_by_tempreason", "open_fact", "own_rank_rel", "outdated_rank_rel", "own_rank_fine", "outdated_rank_fine", "own_months", "outdated_months", *[f"{p}_{w}" for p in ("C", "S", "S5", "F15") for w in ("right", "all")]]
    text = lambda R: "\n".join("\t".join(str(int(v)) if isinstance(v, (bool, np.bool_)) else str(v) for v in r) for r in [head, *R]) + "\n"; lines = [[*r[:4], *r[p0:p0 + 6], *[r[ix[p] + j] for p in ("C", "S", "S5", "F15") for j in (0, 1)]] for r in rows]
    lines.sort(key=lambda r: hashlib.sha256(r[0].encode()).hexdigest())
    for most in (len(lines), 90000, 40000, 15000):                                                      # rows behind the tables, small enough for the result cell
        if len(lzma.compress(text(lines[:most]).encode())) < 1_600_000: break
    open(os.path.join(OUT, "questions.tsv"), "w").write(text(lines[:most])); print("rows saved", min(most, len(lines)), "of", len(lines)); print(json.dumps(res["tables"]["all keys"]["table 2"]))

if __name__ == "__main__": main()
