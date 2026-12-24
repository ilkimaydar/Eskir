"""Job MEM-35: does a newer fact end the older one? All named properties of Wikidata whose statements carry start time (P580) and end time (P582).
Source: the public SPARQL service of QLever (University of Freiburg, https://qlever.dev/api/wikidata), a full copy of Wikidata (CC0) that is kept up to
date; a few properties are asked again at the query service of Wikidata itself and compared. No login, generic client name, one request at a time.
Order: 1 list of properties; 2 what the editors declare; 3 the prediction is written and hashed; 4 only then the dated statements; 5 counts.
Usage: python3 wd.py OUT [--budget SECONDS] [--jobs 8]"""
import collections, csv, datetime as dt, hashlib, json, lzma, math, multiprocessing as mp, os, re, sys, time
import numpy as np

arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "out"
BUDGET, JOBS, DRAWS, SUBJECTS, STATEMENTS = arg("--budget", 3600.0), arg("--jobs", 8), arg("--draws", 10000), 2000, 20000
T0 = time.time(); now = lambda: dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
QL, WQ = "https://qlever.dev/api/wikidata", "https://query.wikidata.org/sparql"
PRE = "".join(f"PREFIX {k}: <{v}>\n" for k, v in {"wd": "http://www.wikidata.org/entity/", "wdt": "http://www.wikidata.org/prop/direct/", "p": "http://www.wikidata.org/prop/", "ps": "http://www.wikidata.org/prop/statement/",
      "pq": "http://www.wikidata.org/prop/qualifier/", "pqv": "http://www.wikidata.org/prop/qualifier/value/", "wikibase": "http://wikiba.se/ontology#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#"}.items())
TEN = {"P35": "head of state", "P127": "owner", "P69": "school", "P6": "head of government", "P488": "chair", "P286": "coach", "P102": "party", "P108": "employer", "P54": "sports team", "P39": "position held"}
# names whose rate by year I had seen in the graph of TimeQuestions at 00:43Z on 2026-12-24, before this plan
SEEN = set("award received|population|position held|member of sports team|significant event|winner|nominated for|replaces|replaced by|total reserves|country|inflation rate|head of government|spouse|located in the administrative territorial entity|parliamentary term|series ordinal|Human Development Index|patronage|head of state|place of publication|GDP (PPP)|employer|electoral district|software version identifier|educated at|chairperson|position played on team / speciality|platform|nominal GDP|member of political party|life expectancy|residence|nominal GDP per capita|PPP GDP per capita|total fertility rate|academic degree|contains the administrative territorial entity|director / manager|country of citizenship|has part(s)|officeholder|work location|sport number|unmarried partner|followed by|has edition or translation|coach of sports team|head coach|occupation|member of".split("|"))
SINGLE, BEST = "Q19474404", "Q52060874"

# ----------------------------------------------------------------------------------------------------------------- asking the service
LOG = []
def cell(x):
    if not x: return None
    if x[0] == "<": x = x[1:-1]
    elif x[0] == '"': x = x[1:x.rfind('"')].replace('\\"', '"').replace("\\t", " ").replace("\\n", " ").replace("\\\\", "\\")
    return x.replace("http://www.wikidata.org/entity/", "").replace("http://wikiba.se/ontology#", "")
def table(text):
    L = text.split("\n"); head = [h.strip().lstrip("?") for h in L[0].rstrip("\r").split("\t")]
    return [dict(zip(head, map(cell, r))) for r in (l.rstrip("\r").split("\t") for l in L[1:] if l.strip()) if len(r) == len(head)]
WAY = {"way": 0}
def post(url, q, way):
    import requests
    H = {"User-Agent": "closing-rate-study/1.0 (python-requests)", "Accept": "text/tab-separated-values"}
    if way == 0: return requests.post(url, data=(PRE + q).encode(), headers={**H, "Content-Type": "application/sparql-query"}, timeout=400)
    if way == 1: return requests.post(url, data={"query": PRE + q}, headers=H, timeout=400)
    return requests.get(url, params={"query": PRE + q}, headers=H, timeout=400)
WAITED = {"s": 0.0, "most": 7200.0}; PAUSE = None
def ask(q, url=QL, name="", tries=4, way=None):
    """The service allows a fixed time of queries per hour and says when to come back: then wait that long (not counted as a failure)."""
    i = 0
    while i < tries:
        t = time.time()
        try: r = post(url, q, WAY["way"] if way is None else way); code, text = r.status_code, r.text; wait = r.headers.get("Retry-After")
        except Exception as e: code, text, wait = 0, f"{type(e).__name__}: {e}"[:300], None
        LOG.append([now(), name, "wikidata" if url == WQ else "qlever", code, len(text), round(time.time() - t, 1), hashlib.sha256(text.encode()).hexdigest()[:16]])
        if code == 200 and text.startswith("?") and "TimeoutException" not in text[-3000:]: time.sleep(1); return table(text)
        said = re.search(r"retry in (\d+) ?s", text)
        if code == 429 and (said or (wait or "").isdigit()) and WAITED["s"] < WAITED["most"]:
            w = min(3600, int(said[1]) if said else int(wait)) + 5
            if PAUSE is not None and url == QL: PAUSE["s"] = w; print(f"   QLever asks to wait {w} s ({name})", flush=True); return None
            WAITED["s"] += w; print(f"   the service asks to wait {w} s ({name}), waited so far {WAITED['s']:.0f} s", flush=True); time.sleep(w); continue
        print("   no table:", name, code, re.sub(r"\s+", " ", text)[:300], flush=True)
        if 400 <= code < 429: break
        time.sleep(8 * 2 ** i); i += 1
    return None

VALUES = """SELECT ?s ?st ?v ?r ?b ?bp ?er ?e ?ep ?h WHERE {
  ?s p:%(p)s ?st . ?st ps:%(p)s ?v . ?st wikibase:rank ?r . ?st pqv:P580 ?bn . ?bn wikibase:timeValue ?b . ?bn wikibase:timePrecision ?bp .
  OPTIONAL { ?st pq:P582 ?er . } OPTIONAL { ?st pqv:P582 ?en . ?en wikibase:timeValue ?e . ?en wikibase:timePrecision ?ep . }
  OPTIONAL { ?s wdt:P31 ?h . VALUES ?h { wd:Q5 } } %(f)s }"""
CLASSES = """SELECT DISTINCT ?v ?c WHERE { ?s p:%(p)s ?st . ?st ps:%(p)s ?v . ?st pqv:P580 ?bn . ?v wdt:P31 ?c . %(f)s }"""
def sample(n):
    """last two digits of the item number, in an order fixed by a hash: independent of the dates"""
    k = max(1, math.ceil(100 * STATEMENTS / max(1, n)))
    if k >= 100: return 1.0, ""
    d = sorted((f"{i:02d}" for i in range(100)), key=lambda x: hashlib.sha256(("kinds sample 20261224" + x).encode()).hexdigest())[:k]
    return k / 100, 'FILTER(REGEX(STR(?s), "(%s)$"))' % "|".join(d)

# ------------------------------------------------------------------------------------------------------------------------------ facts
def day(x):
    m = re.match(r"^([+-]?\d+)-(\d\d)-(\d\d)", x or "")
    return (int(m[1]), int(m[2]), int(m[3])) if m else None
def facts(R, C):
    """one fact per statement: (subject, value, begin, precision, end, precision, end unknown?, human?)"""
    S = {}
    for r in R:
        if not r["b"] or r["r"] == "DeprecatedRank": C["rank deprecated or no date"] += 1; continue
        f = S.setdefault(r["st"], {"s": r["s"], "v": r["v"], "b": set(), "e": set(), "er": r["er"], "h": bool(r["h"])})
        f["b"].add((r["b"], r["bp"])); r["e"] and f["e"].add((r["e"], r["ep"]))
    out = []
    for f in S.values():
        if len(f["b"]) > 1 or len(f["e"]) > 1: C["statement with several begins or ends"] += 1; continue
        (b, bp), = f["b"]; (e, ep), = f["e"] or {(None, None)}; b, e = day(b), day(e); bp, ep = int(bp or 0), int(ep or 0)
        if b is None or bp < 9: C["begin coarser than a year"] += 1; continue
        gone = f["er"] is not None and (e is None or ep < 9)                                   # an end is stated, but not when
        if e is None or ep < 9: e, ep = None, 0
        elif (e[0], e[1] if min(bp, ep) >= 10 else 0) < (b[0], b[1] if min(bp, ep) >= 10 else 0): C["end before begin"] += 1; continue
        out.append((f["s"], f["v"], b, bp, e, ep, gone, f["h"]))
    return out
def cmp(a, ap, b, bp):
    """months from b to a at the coarser of the two precisions (years count as 12)"""
    return (a[0] - b[0]) * 12 + a[1] - b[1] if min(ap, bp) >= 10 else (a[0] - b[0]) * 12
def next_of(V, i):
    x = V[i]
    return next((y for y in V[i + 1:] if y[1] != x[1] and cmp(y[2], y[3], x[2], x[3]) > 0), None)
def disjoint(V):
    """greatest number of facts of which no two overlap (months, a bare year stands as January, as in TempReason)"""
    n, last = 0, None
    for a, z in sorted(((m0(f[2], f[3]), m0(f[4], f[5])) for f in V), key=lambda t: (t[1], t[0])):
        if last is None or a >= last: n, last = n + 1, z
    return n
m0 = lambda d, p: d[0] * 12 + (d[1] if p >= 10 else 1)
SIZE = lambda n: 0 if n == 2 else 1 if n == 3 else 2 if n <= 5 else 3 if n <= 9 else 4
COLS = ["known", "still", "exact", "before", "noend", "gone", "same", "same_still", "other", "other_still", "month", "month_still", "day", "day_still", "day_still_month", "year_long", "gap_year",
        "c_n", "c_still", "f_n", "f_still", "n2", "s2", "n3", "s3", "n45", "s45", "n69", "s69", "n10", "s10", "filter_n", "filter_still"]
def count(V, K):
    """counts of one subject; K: classes of the values"""
    c = collections.Counter(); V = sorted(V, key=lambda f: (f[2][0], f[2][1] if f[3] >= 10 else 0, f[2][2] if f[3] >= 11 else 0, str(f[1]))); size = SIZE(len(V)); ex = []
    B = [f for f in V if f[4]]; passed = disjoint(B) >= 3
    for i, x in enumerate(V):
        y = next_of(V, i)
        if y is None: continue
        if x[4] is None: c["gone" if x[6] else "noend"] += 1; continue
        d = cmp(x[4], x[5], y[2], y[3]); w = d > 0
        c["known"] += 1; c["still" if w else "exact" if d == 0 else "before"] += 1; c["year_long"] += d >= 12; c["gap_year"] += d <= -12
        a = "n2 s2|n3 s3|n45 s45|n69 s69|n10 s10".split("|")[size].split(); c[a[0]] += 1; c[a[1]] += w
        if passed: c["filter_n"] += 1; c["filter_still"] += w
        k = None if x[1] not in K or y[1] not in K else bool(K[x[1]] & K[y[1]])
        if k is not None: c["same" if k else "other"] += 1; c["same_still" if k else "other_still"] += w
        if min(x[5], y[3]) >= 10: c["month"] += 1; c["month_still"] += w
        if min(x[5], y[3]) >= 11:
            z = (dt.date(*x[4]) - dt.date(*y[2])).days if min(x[4][0], y[2][0]) > 0 and ok(x[4]) and ok(y[2]) else None
            if z is not None: c["day"] += 1; c["day_still"] += z > 1; c["day_still_month"] += w
        if w: ex.append((x[0], x[1], x[2][:2], x[4][:2], y[1], y[2][:2], y[4] and y[4][:2], d))
    # the way of TempReason: both dates needed, a bare year stands as January; c without its filter, f with it
    B.sort(key=lambda f: (m0(f[2], f[3]), m0(f[4], f[5])))
    for i, x in enumerate(B):
        y = next((y for y in B[i + 1:] if y[1] != x[1] and m0(y[2], y[3]) > m0(x[2], x[3])), None)
        if y is None: continue
        w = m0(x[4], x[5]) > m0(y[2], y[3]); c["c_n"] += 1; c["c_still"] += w
        if passed: c["f_n"] += 1; c["f_still"] += w
    return [c[k] for k in COLS], ex
def ok(d):
    try: dt.date(*d); return True
    except ValueError: return False

def boot(A, num, den, seed=0, draws=None):
    """percentile interval of sum(num)/sum(den), subjects resampled"""
    A = np.asarray(A, np.int32); draws = draws or DRAWS; rng = np.random.default_rng(20261224 + seed); n = len(A); out = []
    if n == 0 or A[:, den].sum() == 0: return None
    for _ in range(math.ceil(draws / 500)):
        i = rng.integers(0, n, (500, n)); out.append(A[:, num][i].sum(1) / np.maximum(1, A[:, den][i].sum(1)))
    return [round(float(x), 4) for x in np.percentile(np.concatenate(out)[:draws], [2.5, 97.5])]
def analyse(job):
    p, rows, classes = job; C = collections.Counter(); K = collections.defaultdict(set); F = facts(rows, C); ix = {k: i for i, k in enumerate(COLS)}
    for r in classes or []: K[r["v"]].add(r["c"])
    if classes is not None and not any(re.match(r"^Q\d+$", str(f[1])) for f in F[:200]): K = None                    # values are no items: always one sort
    by = collections.defaultdict(list)
    for f in F: by[f[0]].append(f)
    two = sorted((s for s, V in by.items() if len({f[1] for f in V}) >= 2), key=lambda s: hashlib.sha256(("kinds subject 20261224" + s).encode()).hexdigest())
    use = two[:SUBJECTS]; A, ex = [], []
    for s in use:
        a, e = count(by[s], K if K is not None else collections.defaultdict(lambda: {"x"}, {f[1]: {"x"} for f in by[s]})); A.append(a); ex += e
    A = np.array(A, np.int32).reshape(-1, len(COLS)); T = dict(zip(COLS, map(int, A.sum(0)))) if len(A) else dict.fromkeys(COLS, 0)
    ex.sort(key=lambda e: hashlib.sha256(repr(e).encode()).hexdigest())
    r = {"p": p, "statements": len(F), "subjects in the sample": len(by), "with two dated values": len(two), "used": len(use), "human": round(sum(by[s][0][7] for s in use) / max(1, len(use)), 3), **T, "ci": boot(A, ix["still"], ix["known"]) if len(A) else None, "dropped": dict(C)}
    if p in TEN: r["ci_f"], r["ci_c"], r["ci_filter"] = (boot(A, ix[a], ix[b]) for a, b in (("f_still", "f_n"), ("c_still", "c_n"), ("filter_still", "filter_n")))
    return r, A.astype(np.uint8 if A.size and A.max() < 256 else np.uint16), ex[:6]

# ------------------------------------------------------------------------------------------------------------------------ the whole test
def summary(R):
    """declared against not declared; every property counts once"""
    w = np.array([r["still"] / r["known"] for r in R]); d = np.array([r["declared"] != "" for r in R]); big = np.array([r["known"] / r["share"] for r in R]); rng = np.random.default_rng(7); n = len(R)
    h, y = np.array([r["half"] for r in R], float), np.array([r["rest"] for r in R], float)          # measured list: chosen on one half of the subjects, tested on the other
    two = np.array([[r["same"], r["same_still"], r["other"], r["other_still"]] for r in R], float)
    def m(i):
        W, D, G = w[i], d[i], big[i]; o = {}
        a, b = W[D], W[~D]
        o["chance that a declared property has the lower rate"] = float(((a[:, None] < b[None]).mean() + (a[:, None] == b[None]).mean() / 2)) if len(a) and len(b) else np.nan
        o["mean rate, declared"], o["mean rate, not declared"] = a.mean() if len(a) else np.nan, b.mean() if len(b) else np.nan
        for name, g in (("", np.ones(len(W))), (" (weighted by the number of closings)", G)):
            avoid, keep = (g * W * ~D).sum() / (g * W).sum(), (g * (1 - W) * D).sum() / (g * (1 - W)).sum()
            o["wrong closings avoided" + name], o["right closings kept" + name], o["gain over closing at random" + name] = avoid, keep, avoid + keep - 1
        q, Y = h[i] <= .03, y[i]; keep2, avoid2 = ((1 - Y) * q).sum() / (1 - Y).sum(), (Y * ~q).sum() / Y.sum()
        o["measured list: wrong closings avoided"], o["measured list: right closings kept"], o["measured list: gain"] = avoid2, keep2, avoid2 + keep2 - 1
        t = two[i]; t = t[(t[:, 0] >= 30) & (t[:, 2] >= 30)]
        if len(t):
            u, v = t[:, 1] / t[:, 0], t[:, 3] / t[:, 2]; o["values of one class: mean rate"], o["values of two classes: mean rate"], o["difference"], o["share of properties with the higher rate for two classes"] = u.mean(), v.mean(), (v - u).mean(), (v > u).mean()
            o["properties with 30 pairs of either sort"] = float(len(t))
        return o
    P = m(np.arange(n)); B = [m(rng.integers(0, n, n)) for _ in range(min(DRAWS, 10000))]
    return {k: [round(float(v), 4), *[round(float(x), 4) for x in np.nanpercentile([b.get(k, np.nan) for b in B], [2.5, 97.5])]] for k, v in P.items()}

def main():
    os.makedirs(OUT, exist_ok=True); res = {"start": now(), "source": QL}; save = lambda n, o: open(os.path.join(OUT, n), "w", encoding="utf-8").write(o if isinstance(o, str) else json.dumps(o, ensure_ascii=False, default=str))
    tsv = lambda head, rows: "\n".join("\t".join(re.sub(r"\s+", " ", str("" if x is None else x)) for x in r) for r in [head, *rows]) + "\n"
    for w in (0, 1, 2):                                                                                                   # which way of asking works
        WAY["way"] = w; r = ask('SELECT ?l ?d WHERE { wd:P39 rdfs:label ?l . OPTIONAL { wd:P39 <http://schema.org/dateModified> ?d } FILTER(LANG(?l) = "en") }', name="first question", tries=2)
        if r and r[0]["l"] == "position held": break
    else: save("result.json", {**res, "error": "the service does not answer", "log": LOG}); sys.exit(1)
    # 1 list of properties
    L = ask("SELECT ?q (COUNT(?st) AS ?n) WHERE { ?st pq:P580 ?b . ?st pq:P582 ?e . ?s ?p ?st . ?q wikibase:claim ?p . } GROUP BY ?q ORDER BY DESC(?n)", name="list of properties")
    if not L:                                                                                      # second way: properties for which the editors allow both qualifiers, then one count each
        Q = ask("SELECT DISTINCT ?q WHERE { ?q p:P2302 ?c . ?c ps:P2302 wd:Q21510851 . ?c pq:P2306 wd:P580 . ?c pq:P2306 wd:P582 . }", name="properties that allow both") or []
        L = [{"q": x["q"], "n": ((ask("SELECT (COUNT(?st) AS ?n) WHERE { ?s p:%s ?st . ?st pq:P580 ?b . ?st pq:P582 ?e . }" % x["q"], name="count " + x["q"]) or [{"n": 0}])[0]["n"])} for x in Q]
        res["list"] = "second way: properties for which the editors allow both qualifiers"
    N = {x["q"]: int(x["n"]) for x in L if x["q"] and re.match(r"^P\d+$", x["q"])}; res["properties with both dates"] = len(N); P = [q for q, n in N.items() if n >= 200]; res["properties with 200 such statements"] = len(P)
    lab = {x["q"]: x["l"] for x in ask('SELECT ?q ?l WHERE { ?q a wikibase:Property . ?q rdfs:label ?l . FILTER(LANG(?l) = "en") }', name="labels") or []}
    typ = {x["q"]: x["t"] for x in ask("SELECT ?q ?t WHERE { ?q wikibase:propertyType ?t . }", name="types") or []}
    # 2 declarations
    D = ask("SELECT ?q ?t ?r ?sep ?status WHERE { VALUES ?t { wd:%s wd:%s } ?q p:P2302 ?c . ?c ps:P2302 ?t . ?c wikibase:rank ?r . OPTIONAL { ?c pq:P4155 ?sep . } OPTIONAL { ?c pq:P2316 ?status . } }" % (SINGLE, BEST), name="declarations")
    if D is None: save("result.json", {**res, "error": "no declarations", "log": LOG}); sys.exit(1)
    dec, sep = collections.defaultdict(set), collections.defaultdict(set)
    for x in D:
        if x["r"] != "DeprecatedRank": dec[x["q"]].add("single" if x["t"] == SINGLE else "best"); x["sep"] and sep[x["q"]].add(x["sep"])
    # 3 prediction, hashed before any dated value is read
    P.sort(key=lambda q: (q not in TEN, hashlib.sha256(("kinds property 20261224" + q).encode()).hexdigest()))
    pred = tsv(["property", "label", "type", "statements_with_both_dates", "declared", "separators", "predicted_safe", "known_before"], [[q, lab.get(q), typ.get(q), N[q], "+".join(sorted(dec[q])), " ".join(sorted(sep[q])), int(bool(dec[q])), "TempReason" if q in TEN else "seen by year" if lab.get(q) in SEEN else ""] for q in P])
    save("prediction.tsv", pred); res["prediction"] = {"sha256": hashlib.sha256(pred.encode()).hexdigest(), "written": now(), "properties": len(P), "declared": sum(bool(dec[q]) for q in P)}; print("PREDICTION", json.dumps(res["prediction"]), flush=True)
    # 4 and 5
    R, arrays, ex, wait, left = [], {}, {}, [], []
    with mp.Pool(JOBS) as pool:
        for i, q in enumerate(P):
            if time.time() - T0 > BUDGET: left = P[i:]; break
            share, f = sample(N[q]); rows = ask(VALUES % {"p": q, "f": f}, name="values " + q)
            if rows is None: left.append(q); continue
            cl = ask(CLASSES % {"p": q, "f": f}, name="classes " + q) if typ.get(q, "").endswith("WikibaseItem") else []
            wait.append((q, share, pool.apply_async(analyse, ((q, rows, cl),)))); del rows
            if i < 12 or i % 25 == 0: print(f"{i + 1} of {len(P)} {q} {lab.get(q)} after {time.time() - T0:.0f} s", flush=True)
        for q, share, a in wait:
            try: r, A, e = a.get(timeout=900)
            except Exception as x: left.append(q); print("analysis failed", q, repr(x)[:200], flush=True); continue
            ix = COLS.index; h = A[1::2]; g = A[::2]                                                 # order of the subjects is a hash: every second one is a random half
            r.update(label=lab.get(q), type=typ.get(q), declared="+".join(sorted(dec[q])), separators=" ".join(sorted(sep[q])), share=share, all_statements=N[q], known_before="TempReason" if q in TEN else "seen by year" if lab.get(q) in SEEN else "",
                     half=float(h[:, ix("still")].sum() / max(1, h[:, ix("known")].sum())), rest=float(g[:, ix("still")].sum() / max(1, g[:, ix("known")].sum()))); R.append(r); arrays[q] = A; ex[q] = e
    save("properties.json", R); res["left out"] = left; main10 = [COLS.index(c) for c in ("known", "still", "exact", "before", "noend", "same", "same_still", "other", "other_still", "filter_n", "filter_still")]
    for most in (SUBJECTS, 600, 200, 60):                                                                # rows behind the table, small enough for the result cell
        np.savez(os.path.join(OUT, "subjects.npz"), cols=np.array([COLS[c] for c in main10]), **{q: A[:SUBJECTS if q in TEN else most][:, main10] for q, A in arrays.items()}); res["subjects saved per property"] = most
        if len(lzma.compress(open(os.path.join(OUT, "subjects.npz"), "rb").read())) < 1_300_000: break
    ids = sorted({x for e in ex.values() for t in e for x in (t[0], t[1], t[4]) if re.match(r"^Q\d+$", str(x))}); name = {}
    for i in range(0, len(ids), 400):
        for x in ask('SELECT ?i ?l WHERE { VALUES ?i { %s } ?i rdfs:label ?l . FILTER(LANG(?l) = "en") }' % " ".join("wd:" + x for x in ids[i:i + 400]), name="labels of the examples") or []: name[x["i"]] = x["l"]
    save("examples.tsv", tsv(["property", "label", "subject", "old value", "old begins", "old ends", "new value", "new begins", "new ends", "months of overlap"], [[q, lab.get(q), name.get(t[0], t[0]), name.get(t[1], t[1]), "-".join(map(str, t[2])), "-".join(map(str, t[3])), name.get(t[4], t[4]), "-".join(map(str, t[5])), "-".join(map(str, t[6])) if t[6] else "", t[7]] for q, e in ex.items() for t in e]))
    good = [r for r in R if r["with two dated values"] >= 100 and r["known"] >= 50]; new = [r for r in good if r["p"] not in TEN]; res["properties counted"] = len(R); res["properties in the test"] = len(new)
    for k, S in (("all but the ten of TempReason", new), ("only properties whose rate nobody here had seen", [r for r in new if not r["known_before"]]), ("mostly about persons", [r for r in new if r["human"] >= .5]), ("declared with a date as separator, against the rest", [{**r, "declared": r["declared"] if set(r["separators"].split()) & {"P580", "P582", "P585"} else ""} for r in new])):
        if len(S) > 3 and len({bool(r["declared"]) for r in S}) == 2: res[k] = {"properties": len(S), "declared": sum(r["declared"] != "" for r in S), "share with at most 3 percent wrong, declared": round(float(np.mean([r["still"] / r["known"] <= .03 for r in S if r["declared"]])), 4), "share with at most 3 percent wrong, not declared": round(float(np.mean([r["still"] / r["known"] <= .03 for r in S if not r["declared"]])), 4), **summary(S)}
    res["ten"] = {q: {k: r[k] for k in ("label", "declared", "used", "known", "still", "exact", "before", "noend", "gone", "ci", "c_n", "c_still", "ci_c", "f_n", "f_still", "ci_f", "filter_n", "filter_still", "ci_filter", "month", "month_still", "day", "day_still", "day_still_month")} for q in TEN for r in R if r["p"] == q}
    # the same questions at the service of Wikidata itself
    chk = []
    for q in [q for q in P if 300 <= N[q] <= 2000][:8]:
        a, b = ask(VALUES % {"p": q, "f": ""}, name="again " + q), ask(VALUES % {"p": q, "f": ""}, url=WQ, name="official " + q, tries=2, way=1); time.sleep(5)
        if a is None or b is None: chk.append([q, "no answer"]); continue
        k = lambda T: {(x["st"].split("/")[-1].lower().replace("$", "-"), (x["b"] or "")[:10], (x["e"] or "")[:10]) for x in T if x["st"]}
        A, B = k(a), k(b); chk.append([q, len(A), len(B), len(A & B)])
    res["compared with query.wikidata.org: property, statements here, there, in both"] = chk; res["requests"] = len(LOG); res["bytes"] = sum(x[4] for x in LOG); res["end"] = now(); res["seconds"] = round(time.time() - T0)
    save("requests.tsv", tsv(["time", "what", "service", "status", "bytes", "seconds", "sha256_16"], LOG)); save("result.json", res); print(json.dumps({k: v for k, v in res.items() if k != "ten"}, default=str)[:6000])
    for q, r in res["ten"].items(): print(q, json.dumps(r))

if __name__ == "__main__": main()
