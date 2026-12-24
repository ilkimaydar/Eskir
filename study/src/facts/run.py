"""Job MEM-33: the test on half B of 'closing by kind of fact' (PLAN_KINDS.md, addenda 1 and 2) and the other counts. Parts run side by side:
tempreason  Table 1 (all subjects and by half) and Table 2 (questions of half B); every choice stands in CHOICES below and was made on half A
tkbc        Wikidata part of the tkbc archive, without the unnamed relation 385: subjects resampled
register    seats of the US Congress (complete register), by month and by day: seats resampled
software    'version V of product P is supported' (endoflife.date), the kind that the design review added: products resampled
Usage: python3 run.py OUT [--draws 10000]"""
import collections, datetime as dt, hashlib, io, json, math, multiprocessing as mp, os, re, sys, tarfile, time
import numpy as np
import loaders as L, tr

OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "out"
DRAWS = int(sys.argv[sys.argv.index("--draws") + 1]) if "--draws" in sys.argv else 10000
half = lambda s: "A" if int(hashlib.sha256(("kinds split 20261224" + s).encode()).hexdigest()[-1], 16) % 2 == 0 else "B"
def save(name, obj):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f: f.write(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=float))
def tsv(name, head, rows): save(name, "\n".join("\t".join(re.sub(r"\s+", " ", str(x)) for x in r) for r in [head, *rows]) + "\n")

# ---------------------------------------------------------------------------------------------- choices made on half A, wrong closings there
RATE = {"P127": 0, "P69": .0073, "P35": .0124, "P6": .0143, "P488": .0201, "P102": .0276, "P286": .0291, "P108": .0488, "P54": .0907, "P39": .1192}
FINE = {"P127": 0, "P39 seat, then next seat of the same house": .0020, "P69": .0073, "P35": .0124, "P6": .0143, "P488": .0201, "P102": .0276, "P286": .0291, "P54 club, then club": .0400, "P108": .0488, "P54 national team, then national team": .1013,
        "P39 post, then a similar post": .1053, "P39 post, then another post": .1410, "P39 post, then a seat": .2000, "P39 seat, then seat in another house": .2807, "P54 national team, then club": .3128, "P39 seat, then a post": .4009, "P54 club, then national team": .6099}
SAFE = [r for r in RATE if RATE[r] <= .03]
DELAY = [0, 1, 3, 6, 12, 24, 36, 60, 96, 120, 240]                       # third sweep: close every kind, but only when the newer fact is more than so many months old
def policies(declared):
    rel, fine = (lambda S: lambda x, y: x["rel"] in S), (lambda S: lambda x, y: tr.sort_of(x, y) in S)
    P = {"K keep everything": lambda x, y: False, "C close every kind": lambda x, y: True, "S close the 7 safe relations": rel(set(SAFE)), "S5 safe relations and employer": rel(set(SAFE) | {"P108"}),
         "F3 close finer kinds up to 3 percent": fine({k for k in FINE if FINE[k] <= .03}), "F5 finer kinds up to 5 percent": fine({k for k in FINE if FINE[k] <= .05}), "F15 finer kinds up to 15 percent": fine({k for k in FINE if FINE[k] <= .15})}
    if declared is not None: P["W close what the editors declare single-valued"] = rel(set(declared))
    return P
def declared_now():
    """which of the ten relations carry a single-value or single-best-value constraint in Wikidata today"""
    import requests
    q = "PREFIX wd: <http://www.wikidata.org/entity/> PREFIX p: <http://www.wikidata.org/prop/> PREFIX ps: <http://www.wikidata.org/prop/statement/> PREFIX wikibase: <http://wikiba.se/ontology#> SELECT ?q ?t ?r WHERE { VALUES ?q { %s } VALUES ?t { wd:Q19474404 wd:Q52060874 } ?q p:P2302 ?c . ?c ps:P2302 ?t . ?c wikibase:rank ?r . }" % " ".join("wd:" + r for r in RATE)
    for i in range(3):
        try:
            r = requests.get("https://qlever.dev/api/wikidata", params={"query": q}, headers={"User-Agent": "closing-rate-study/1.0 (python-requests)", "Accept": "text/tab-separated-values"}, timeout=120); print("declared:", r.status_code, r.text[:900], flush=True)
            if r.status_code == 200 and r.text.startswith("?"): return sorted({re.search(r"P\d+", l)[0] for l in r.text.split("\n")[1:] if "entity/P" in l and "Deprecated" not in l})
        except Exception as e: print("declared: no answer", repr(e)[:200], flush=True)
        time.sleep(5 * 2 ** i)
    return None

# ------------------------------------------------------------------------------------------------------------- resampling of whole subjects
def resample(M, f, seed=0, draws=None):
    """M: one row of sums per subject; f: sums -> dict of values. Returns {name: [value, low, high]}"""
    M = np.asarray(M, np.float64); n, draws = len(M), draws or DRAWS; rng = np.random.default_rng(20261224 + seed); S = []; step = max(1, min(500, int(4e7 / max(1, n))))
    for _ in range(math.ceil(draws / step)): S.append(np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(step)]).astype(np.float64) @ M)
    B = f(np.concatenate(S)[:draws].T); P = f(M.sum(0)[:, None])
    return {k: [round(float(P[k][0]), 5), *[round(float(x), 5) for x in np.nanpercentile(B[k], [2.5, 97.5])]] for k in P}
div = lambda a, b: np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=np.asarray(b) > 0)
def per(rows, key=lambda r: r[0]):
    """rows (subject, numbers...) -> matrix with one row per subject"""
    D = {}
    for r in rows:
        k = key(r); D[k] = [a + b for a, b in zip(D[k], r[1:])] if k in D else list(r[1:])
    return np.array(list(D.values()), np.float64)

def disjoint(V):
    n, last = 0, ""
    for f in sorted(V, key=lambda f: (f["z"], f["a"])):
        if f["a"] >= last: n, last = n + 1, f["z"]
    return n
SIZES = [(2, 2), (3, 3), (4, 5), (6, 9), (10, 10 ** 6)]
name = lambda lo, hi: str(lo) if lo == hi else f"{lo} and more" if hi > 1000 else f"{lo}-{hi}"

def tempreason():
    F, Q = [], []
    for k in ("train", "val", "test"):
        f, q = L.facts_tempreason(L.fetch(f"tempreason_{k}_l2").decode("utf-8").splitlines())
        F += [(k, *x["key"].split("_")[1:3], x["value"], x["valid_from"], x["valid_to"]) for x in f]
        Q += [(k, *x["did"].split("_")[1:3], x["qid"].split("_")[-1], L._month(re.sub(r"^(\w+) \d+, (\d+)$", r"\1 \2", x["asked_at"])) or x["asked_at"], x["text"], " | ".join(map(str, x["gold"]))) for x in q]
    os.makedirs("work", exist_ok=True); w = lambda n, h, R: open(n, "w", encoding="utf-8").write("\n".join("\t".join(re.sub(r"[\t\r\n]+", " ", str(x)) for x in r) for r in [h, *R]) + "\n")
    w("work/f.tsv", ["file", "subject", "relation", "sentence", "from", "to"], F); w("work/q.tsv", ["file", "subject", "relation", "n", "month", "question", "gold"], Q)
    F, Q = tr.load("work/f.tsv", "work/q.tsv"); K = tr.by_key(F); P = tr.pairs(F); R = {"facts": len(F), "questions": len(Q), "keys": len(K), "pairs": len(P)}
    R["keys by greatest number of facts that do not overlap"] = dict(collections.Counter(min(5, disjoint(V)) for V in K.values())); R["keys by number of facts"] = dict(sorted(collections.Counter(min(20, len(V)) for V in K.values()).items()))
    # Table 1
    T1 = {}
    def table(name, S):
        M = per([(x["subject"], 1, (o := tr.outcome(x, y)) == "still true", o == "exact", o == "ended before", (s := tr.sure(x, y)) == "still true", s == "cannot tell") for x, y in S])
        T1[name] = {"pairs": len(S), "subjects": len(M), **resample(M, lambda c: {"still true": div(c[1], c[0]), "exact": div(c[2], c[0]), "ended before": div(c[3], c[0]), "surely still true": div(c[4], c[0]), "cannot tell if a January is a bare year": div(c[5], c[0])})}
    H = {"A": [p for p in P if half(p[0]["subject"]) == "A"], "B": [p for p in P if half(p[0]["subject"]) == "B"], "all": P}
    for h, S in H.items():
        table(f"{h} | all ten", S); table(f"{h} | the 7 safe", [p for p in S if p[0]["rel"] in SAFE]); table(f"{h} | the 3 others", [p for p in S if p[0]["rel"] not in SAFE])
        for r in RATE: table(f"{h} | {r} {tr.NAMES[r]}", [p for p in S if p[0]["rel"] == r])
        for k in FINE:
            if k not in RATE: table(f"{h} | {k}", [p for p in S if tr.sort_of(*p) == k])
    R["table 1"] = T1
    # referee (a): size; (b): length of the overlaps; (c): length of the gaps; all subjects
    Z = {}
    for r in ["all", *RATE, "P39 seat, then a post", "P39 seat, then next seat of the same house", "P54 club, then club", "P54 club, then national team"]:
        S = P if r == "all" else [p for p in P if (p[0]["rel"] if r in RATE else tr.sort_of(*p)) == r]
        g = [tr.months(x["z"], y["a"]) for x, y in S]; o, e = [-v for v in g if v < 0], [v for v in g if v > 0]; q = lambda v: [float(x) for x in np.percentile(v, [25, 50, 75])] if v else None
        Z[r] = {"wrong by number of facts of the key": {name(lo, hi): [len(s := [p for p in S if lo <= len(K[p[0]["key"]]) <= hi]), sum(tr.outcome(*p) == "still true" for p in s)] for lo, hi in SIZES}, "overlap in months, quartiles": q(o), "overlaps of a year and more": [sum(v >= 12 for v in o), len(o)],
                "gap in months, quartiles": q(e), "gaps 1, 2-11, 12-23, 24-59, 60 and more months": [sum(v == 1 for v in e), sum(2 <= v < 12 for v in e), sum(12 <= v < 24 for v in e), sum(24 <= v < 60 for v in e), sum(v >= 60 for v in e)], "gap of a year and more, share of all pairs": round(sum(v >= 12 for v in e) / max(1, len(S)), 4)}
    c = collections.Counter(x["subject"] for x, y in P if tr.outcome(x, y) == "still true"); n = len({x["subject"] for x, _ in P}); Z["share of the wrong closings from the tenth of subjects with most"] = round(sum(v for _, v in c.most_common(math.ceil(n / 10))) / sum(c.values()), 4); Z["subjects with a wrong closing"] = [len(c), n]; R["referee"] = Z
    # what explains a wrong closing: rates of cells from half A, log loss on half B
    cell = {"relation": lambda x, y: x["rel"], "size": lambda x, y: next(i for i, (lo, hi) in enumerate(SIZES) if lo <= len(K[x["key"]]) <= hi), "finer kind": tr.sort_of,
            "begun before": lambda x, y: min(5, sum(f["a"] <= x["a"] for f in K[x["key"]])), "alike": lambda x, y: int(5 * tr.alike(x["v"], y["v"]))}
    X = {"relation": ["relation"], "size": ["size"], "relation and size": ["relation", "size"], "finer kind": ["finer kind"], "finer kind and size": ["finer kind", "size"], "relation and likeness of the two values": ["relation", "alike"], "relation and number begun so far": ["relation", "begun before"]}
    base = np.mean([tr.outcome(*p) == "still true" for p in H["A"]]); ll = lambda p, w: -math.log(p if w else 1 - p); loss = {}
    for m, ks in X.items():
        C = collections.defaultdict(lambda: [0, 0]); f = lambda x, y: tuple(cell[k](x, y) for k in ks)
        first = collections.defaultdict(lambda: [0, 0])
        for x, y in H["A"]:
            w = tr.outcome(x, y) == "still true"
            for D, k in ((C, f(x, y)), (first, f(x, y)[0])): D[k][0] += 1; D[k][1] += w
        back = lambda k: (first[k][1] + base) / (first[k][0] + 1)
        loss[m] = [ll(min(.999, max(.001, (C[f(x, y)][1] + back(f(x, y)[0])) / (C[f(x, y)][0] + 1))), tr.outcome(x, y) == "still true") for x, y in H["B"]]
    null = [ll(base, tr.outcome(x, y) == "still true") for x, y in H["B"]]; M = per([(x["subject"], null[i], *[loss[m][i] for m in X]) for i, (x, y) in enumerate(H["B"])])
    names = list(X); R["share of the log loss of half B that is explained (cells learnt on half A)"] = resample(M, lambda c: {**{m: 1 - c[1 + i] / c[0] for i, m in enumerate(names)}, "finer kind minus relation": (c[1] - c[1 + names.index("finer kind")]) / c[0], "relation and size minus relation": (c[1] - c[1 + names.index("relation and size")]) / c[0], "finer kind and size minus finer kind": (c[1 + names.index("finer kind")] - c[1 + names.index("finer kind and size")]) / c[0]})
    # Table 2
    dec = declared_now(); R["declared single-valued today"] = dec; POL = policies(dec); J = {}; rows = []; ord_r, ord_f = {r: i + 1 for i, r in enumerate(RATE)}, {k: i + 1 for i, k in enumerate(FINE)}; NEVER = 99
    for q in Q:
        V, t = K[q["key"]], q["t"]; n = int(q["n"]); own = V[n] if n < len(V) and V[n]["v"] in q["gold"] and V[n]["a"] <= t <= V[n]["z"] else None; h = half(q["subject"]); z = []
        for close in POL.values():
            right, every, old, clean, shown = tr.judge(V, q, close); S = {id(f) for f in tr.shown(V, t, close)}; z += [right, every, old, clean, own is not None and id(own) not in S]
        rk = {}                                                                                   # step of the sweep at which a fact is closed
        for x in V:
            if x["a"] > t: continue
            Y = [y for y in V if x["a"] < y["a"] < t and y["v"] != x["v"]]; rk[id(x)] = (min((ord_r[y["rel"]] for y in Y), default=NEVER), min((ord_f[tr.sort_of(x, y)] for y in Y), default=NEVER))
        old = [rk[id(x)] for x in V if x["a"] <= t and x["z"] < t]; mine = rk[id(own)] if own else (NEVER, NEVER)
        since = lambda x: max((tr.months(y["a"], t) for y in V if x["a"] < y["a"] < t and y["v"] != x["v"]), default=-1)       # months since the first newer fact began
        young = min((since(x) for x in V if x["a"] <= t and x["z"] < t), default=NEVER * 1000)
        rows.append((q["subject"], q["rel"], h, own is not None, *z, mine[0], max((o[0] for o in old), default=0), mine[1], max((o[1] for o in old), default=0), sum(f["a"] <= t <= f["z"] for f in V), since(own) if own else -1, young))
    m = 5; names = list(POL); base_i = 4; B = [r for r in rows if r[2] == "B"]; T2 = {}
    def second(S):
        M = per([(r[0], 1, r[3], *r[base_i:base_i + m * len(names)]) for r in S]); ix = lambda p, j: 2 + names.index(p) * m + j
        def f(c):
            o = {}
            for p in names:
                for j, what in enumerate(("right", "all right", "outdated shown", "clean")): o[f"{p} | {what}"] = c[ix(p, j)] / c[0]
                o[f"{p} | loses its own fact"] = div(c[ix(p, 4)], c[1])
            for a, b in (("S close the 7 safe relations", "C close every kind"), ("S close the 7 safe relations", "K keep everything"), ("F15 finer kinds up to 15 percent", "S close the 7 safe relations"), ("F15 finer kinds up to 15 percent", "C close every kind"), ("C close every kind", "K keep everything")):
                for j, what in enumerate(("right", "all right", "outdated shown", "clean")): o[f"{a[:3].strip()} minus {b[0]} | {what}"] = (c[ix(a, j)] - c[ix(b, j)]) / c[0]
            return o
        return {"questions": len(S), "subjects": len(M), **resample(M, f, draws=min(DRAWS, 10000))}
    T2["B | all ten"] = second(B); T2["A | all ten"] = second([r for r in rows if r[2] == "A"])
    for r in RATE: T2[f"B | {r} {tr.NAMES[r]}"] = second([x for x in B if x[1] == r])
    R["table 2"] = T2
    # second choice, by costs: questions freed of every outdated fact by closing, against questions that lose their own fact
    k, c = base_i + names.index("K keep everything") * m, base_i + names.index("C close every kind") * m; G = {}
    for r in ["all ten", *RATE]:
        S = [x for x in B if r in ("all ten", x[1])]; G[r] = {"freed": sum(x[k + 2] and not x[c + 2] for x in S), "own fact lost": sum(x[c + 4] for x in S), **resample(per([(x[0], x[k + 2] and not x[c + 2], x[c + 4]) for x in S]), lambda s: {"freed / (freed + lost)": div(s[0], s[0] + s[1])})}
    R["closing by costs, half B"] = {"needed": .75, **G}
    # both sweeps on half B: own fact lost and outdated shown after the first k classes are closed
    p0 = base_i + m * len(names); nr, nf = len(RATE), len(FINE)
    def curve(r): return [r[3], 1] + [r[p0] <= s for s in range(nr + 1)] + [r[p0 + 1] > s for s in range(nr + 1)] + [r[p0 + 2] <= s for s in range(nf + 1)] + [r[p0 + 3] > s for s in range(nf + 1)] + [r[p0 + 5] > d for d in DELAY] + [r[p0 + 6] <= d for d in DELAY]
    M = per([(r[0], *curve(r)) for r in B])
    def f(c):
        a = 2; lr, a = c[a:a + nr + 1] / c[0], a + nr + 1; ur, a = c[a:a + nr + 1] / c[1], a + nr + 1; lf, a = c[a:a + nf + 1] / c[0], a + nf + 1; uf, a = c[a:a + nf + 1] / c[1], a + nf + 1; ld, ud, o = c[a:a + len(DELAY)] / c[0], c[a + len(DELAY):a + 2 * len(DELAY)] / c[1], {}
        for i, d in enumerate(DELAY): o[f"after {d:03d} months lost"], o[f"after {d:03d} months outdated"] = ld[i], ud[i]
        for s in range(nr + 1): o[f"relation {s:02d} lost"], o[f"relation {s:02d} outdated"] = lr[s], ur[s]
        for s in range(nf + 1): o[f"finer {s:02d} lost"], o[f"finer {s:02d} outdated"] = lf[s], uf[s]
        def at(l, u, g):                                                                          # loss where the share of outdated answers is g, between the neighbouring steps
            r = np.empty(l.shape[1])
            for j in range(l.shape[1]): r[j] = np.interp(-g, -u[:, j], l[:, j])
            return r
        for g in (.2, .3):
            x, y, w = at(lr, ur, g), at(lf, uf, g), at(ld[::-1], ud[::-1], g); z = lr[-1] * (ur[0] - g) / (ur[0] - ur[-1])
            o[f"lost at {g:.0%} outdated: relation"], o[f"lost at {g:.0%} outdated: finer kind"], o[f"lost at {g:.0%} outdated: closing at random"], o[f"lost at {g:.0%} outdated: finer minus relation"], o[f"lost at {g:.0%} outdated: relation minus random"], o[f"lost at {g:.0%} outdated: waiting"], o[f"lost at {g:.0%} outdated: waiting minus random"], o[f"lost at {g:.0%} outdated: finer kind minus waiting"] = x, y, z, y - x, x - z, w, w - z, y - w
        return o
    R["sweeps, half B"] = resample(M, f); R["order of the sweeps"] = [list(RATE), list(FINE)]
    tsv("questions.tsv", ["subject", "relation", "half", "own_known", "own_rank_rel", "outdated_rank_rel", "own_rank_fine", "outdated_rank_fine", "facts_that_hold", "own_months_since_newer", "outdated_months_since_newer", *[f"{p.split()[0]}_{w}" for p in names for w in ("right", "all", "old", "clean", "lost")]], [[r[0], r[1], r[2], int(r[3]), *r[p0:p0 + 7], *map(int, r[base_i:p0])] for r in rows])
    tsv("pairs.tsv", ["subject", "relation", "half", "kind", "facts", "old_begins", "old_ends", "new_begins", "outcome", "sure"], [[x["subject"], x["rel"], half(x["subject"]), ord_f[tr.sort_of(x, y)], len(K[x["key"]]), x["a"], x["z"], y["a"], tr.outcome(x, y)[0], tr.sure(x, y)[0]] for x, y in P])
    save("part_tempreason.json", R); print("tempreason done", json.dumps({k: R[k] for k in ("facts", "questions", "pairs", "keys by greatest number of facts that do not overlap")}), flush=True)

def tkbc():
    D = collections.defaultdict(list)
    for p, blob in L.tar_files(L.fetch("tkbc"), lambda p: "wikidata" in p.lower() and p.rsplit("/", 1)[-1] in ("train", "valid", "test")):
        for line in blob.decode("utf-8", "replace").split("\n"):
            x = line.split("\t")
            if len(x) < 5: continue
            b, e = re.match(r"\+?(\d{4})-(\d\d)-(\d\d)", x[3]), re.match(r"\+?(\d{4})-(\d\d)-(\d\d)", x[4])
            if not b or not 1000 <= int(b[1]) <= 2100: continue
            b, e = "-".join(b.groups()), "-".join(e.groups()) if e and int(e[1]) <= 2100 else None
            if e and e < b: continue
            D[x[0], x[1]].append((b, e or "9999", x[2], e))
    jan = lambda d: d[5:] in ("01-01", "00-00"); rows = collections.defaultdict(list); keys = [0, 0]
    for (s, r), V in D.items():
        V = sorted(set(V)); out = [0] * 6; n = 0; last = ""
        for b, e in sorted(((v[0], v[1]) for v in V), key=lambda t: (t[1], t[0])):
            if b >= last: n, last = n + 1, e
        for i, (b, _, o, e) in enumerate(V):
            nx = next((v for v in V[i + 1:] if v[0] > b and v[2] != o), None)
            if nx is None or e is None: continue
            a = nx[0]; out[0] += 1; out[1] += e[:4] > a[:4]; out[2] += e[:4] == a[:4]
            if not (jan(a) or jan(e) or jan(b)): out[3] += 1; out[4] += e > a; out[5] += e[:4] > a[:4]
        if out[0]: rows[r].append((s, *out, n >= 3))
    def t(S):
        f = lambda c: {"still true by year": div(c[1], c[0]), "same year": div(c[2], c[0]), "exact dates: still true by day": div(c[4], c[3]), "exact dates: still true by year": div(c[5], c[3])}
        M = per([x[:7] for x in S]); r = {"pairs": int(M[:, 0].sum()), "pairs with exact dates": int(M[:, 3].sum()), "subjects": len(M), **resample(M, f, draws=min(DRAWS, 2000))}; T = [x[:7] for x in S if x[7]]
        if T: M = per(T); r["only keys with three facts that do not overlap"] = {"pairs": int(M[:, 0].sum()), "subjects": len(M), **resample(M, f, draws=min(DRAWS, 2000))}
        return r
    big = sorted((r for r in rows if r != "385"), key=lambda r: -sum(x[1] for x in rows[r]))[:20]
    save("part_tkbc.json", {"all without relation 385": t([x for r in rows if r != "385" for x in rows[r]]), "relation 385, no name in the archive": t(rows["385"]), **{"relation " + r: t(rows[r]) for r in big}}); print("tkbc done", flush=True)

def register():
    F = L.facts_legislators(json.loads(L.fetch("legislators_historical")), json.loads(L.fetch("legislators_current"))); K = collections.defaultdict(list); R = {}
    for f in F: K[f["key"]].append(f)
    for what, cut in (("month", 7), ("day", 10)):
        for which in ("all seats", "seats with one member"):
            rows = []
            for k, V in K.items():
                if which != "all seats" and (any(f["several"] for f in V) or k.split("/")[-1] in ("0", "-1", "None")): continue
                V = sorted(V, key=lambda f: (f["valid_from"], f["valid_to"]))
                for i, x in enumerate(V):
                    y = next((y for y in V[i + 1:] if y["valid_from"][:cut] > x["valid_from"][:cut] and y["value"] != x["value"]), None)
                    if y is None: continue
                    a, b = x["valid_to"], y["valid_from"]; g = (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days; rows.append((k, 1, a[:cut] > b[:cut], a[:cut] == b[:cut], g >= 365, 31 <= g < 365))
            M = per(rows); R[f"{which}, by {what}"] = {"pairs": len(rows), "seats": len(M), **resample(M, lambda c: {"still true": div(c[1], c[0]), "exact": div(c[2], c[0]), "gap of a year and more": div(c[3], c[0]), "gap of one month to a year": div(c[4], c[0])})}
    save("part_register.json", R); print("register", json.dumps(R), flush=True)

def software():
    import yaml, urllib.request
    data = urllib.request.urlopen(urllib.request.Request("https://codeload.github.com/endoflife-date/endoflife.date/tar.gz/refs/heads/master", headers={"User-Agent": "python-urllib"}), timeout=300).read(); info = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "read": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    day = lambda x: x.date() if isinstance(x, dt.datetime) else x if isinstance(x, dt.date) else dt.date.fromisoformat(x[:10]) if isinstance(x, str) and re.match(r"\d{4}-\d\d-\d\d", x) else None
    rows, late, unknown, products = [], [], 0, 0
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t:
            if "/products/" not in m.name or not m.name.endswith(".md") or not m.isfile(): continue
            try: d = yaml.safe_load(t.extractfile(m).read().decode("utf-8", "replace").split("\n---")[0].lstrip("-\n"))
            except yaml.YAMLError: continue
            if not isinstance(d, dict) or not isinstance(d.get("releases"), list): continue
            products += 1; V = sorted(((day(r.get("releaseDate")), r.get("eol")) for r in d["releases"] if isinstance(r, dict) and day(r.get("releaseDate"))), key=lambda r: r[0])
            for i, (a, e) in enumerate(V):
                b = next((x[0] for x in V[i + 1:] if x[0] > a), None)
                if b is None: continue
                if e is not False and day(e) is None: unknown += 1; continue
                e = None if e is False else day(e); w = e is None or e > b; rows.append((m.name, 1, w, not w and e == b, not w and e < b)); e and w and late.append((e - b).days)
    M = per(rows); r = {**info, "products": products, "pairs": len(rows), "products with a pair": len(M), "end of support not given": unknown, "days of support after the next release, quartiles": [float(x) for x in np.percentile(late, [25, 50, 75])], **resample(M, lambda c: {"still true": div(c[1], c[0]), "exact": div(c[2], c[0]), "ended before": div(c[3], c[0])})}
    save("part_software.json", r); print("software", json.dumps(r), flush=True)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); J = {f.__name__: mp.Process(target=f) for f in (tempreason, tkbc, register, software)}
    [p.start() for p in J.values()]; [p.join() for p in J.values()]
    R = {"seconds": round(time.time() - t0), "exit_codes": {k: p.exitcode for k, p in J.items()}, "sha256": {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (os.path.abspath(__file__), tr.__file__, L.__file__)}}
    for k in J:
        p = os.path.join(OUT, f"part_{k}.json")
        if os.path.exists(p): R[k] = json.load(open(p))
    save("result.json", R); sys.exit(any(R["exit_codes"].values()))
