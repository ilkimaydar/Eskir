"""Job MEM-41: the table over all properties from the query service of Wikidata itself (query.wikidata.org), the source that the design step had named first. Same list and
prediction as MEM-35 (prediction.tsv, written and hashed there at 00:59:35Z before any date was asked), same sample, same order of the subjects, same count (wd.py) and
same test; one property per query, one request at a time, waiting as the service says. MEM-39b asks QLever for what is missing here.
Usage: python3 official.py OUT [--budget SECONDS]"""
import collections, csv, hashlib, json, lzma, multiprocessing as mp, os, re, sys, time
import numpy as np
import wd

OUT = sys.argv[1]; BUDGET = wd.arg("--budget", 6000.0); T0 = time.time(); os.makedirs(OUT, exist_ok=True)
BLOCK = '{ ?s p:%(p)s ?st . ?st ps:%(p)s ?v . BIND("%(p)s" AS ?q) }'
MANY = """SELECT ?q ?s ?st ?v ?r ?b ?bp ?er ?e ?ep ?h WHERE { %s
  ?st wikibase:rank ?r . ?st pqv:P580 ?bn . ?bn wikibase:timeValue ?b . ?bn wikibase:timePrecision ?bp .
  OPTIONAL { ?st pq:P582 ?er . } OPTIONAL { ?st pqv:P582 ?en . ?en wikibase:timeValue ?e . ?en wikibase:timePrecision ?ep . }
  OPTIONAL { ?s wdt:P31 ?h . VALUES ?h { wd:Q5 } } }"""
MANYC = "SELECT DISTINCT ?q ?v ?c WHERE { %s ?st pqv:P580 ?bn . ?v wdt:P31 ?c . }"
OV = """SELECT ?s ?st ?v ?r ?b ?bp ?er ?e ?ep ?h WHERE {
  ?s p:%(p)s ?st . ?st ps:%(p)s ?v . ?st pqv:P580 ?bn . ?st wikibase:rank ?r . ?bn wikibase:timeValue ?b . ?bn wikibase:timePrecision ?bp .
  OPTIONAL { ?st pq:P582 ?er . } OPTIONAL { ?st pqv:P582 ?en . ?en wikibase:timeValue ?e . ?en wikibase:timePrecision ?ep . }
  OPTIONAL { ?s wdt:P31 wd:Q5 . BIND(wd:Q5 AS ?h) } %(f)s }"""
KEY = lambda *x: hashlib.sha256(("pair 20261224" + repr(x)).encode()).hexdigest()
def work(job):
    """the count of wd.py, and up to 60 pairs of the same subjects by hash, up to 30 of them with an older fact that went on"""
    p, rows, classes = job; r, A, ex = wd.analyse(job); C = collections.Counter(); K = collections.defaultdict(set); by = collections.defaultdict(list); P = []
    for x in classes or []: K[x["v"]].add(x["c"])
    for f in wd.facts(rows, C): by[f[0]].append(f)
    use = sorted((s for s, V in by.items() if len({f[1] for f in V}) >= 2), key=lambda s: hashlib.sha256(("kinds subject 20261224" + s).encode()).hexdigest())[:wd.SUBJECTS]
    for s in use:
        V = sorted(by[s], key=lambda f: (f[2][0], f[2][1] if f[3] >= 10 else 0, f[2][2] if f[3] >= 11 else 0, str(f[1])))
        for i, x in enumerate(V):
            y = wd.next_of(V, i)
            if y is None or x[4] is None: continue
            d = wd.cmp(x[4], x[5], y[2], y[3]); k = "" if x[1] not in K or y[1] not in K else "one" if K[x[1]] & K[y[1]] else "two"; day = lambda t, q: "-".join(f"{v:02d}" for v in t[:q - 8])
            P.append((KEY(p, s, x[1], x[2], y[1], y[2]), "still true" if d > 0 else "exact" if d == 0 else "ended before", s, x[1], y[1], day(x[2], x[3]), day(x[4], x[5]), day(y[2], y[3]), k, len(V)))
    P.sort(); on = [q for q in P if q[1] == "still true"][:30]; off = [q for q in P if q[1] != "still true"][:60 - len(on)]
    return r, A, ex, sorted(on + off)
save = lambda n, o: open(os.path.join(OUT, n), "w", encoding="utf-8").write(o if isinstance(o, str) else json.dumps(o, ensure_ascii=False, default=str))

def batches(P, N):
    small, one = [q for q in P if N[q] <= wd.STATEMENTS], [[q] for q in P if N[q] > wd.STATEMENTS and q in wd.TEN] + [[q] for q in P if N[q] > wd.STATEMENTS and q not in wd.TEN]; out, cur, n = [], [], 0
    for q in small:
        if cur and (len(cur) == 40 or n + N[q] > 60000): out.append(cur); cur, n = [], 0
        cur.append(q); n += N[q]
    out += [cur] if cur else []; both = []                                                    # small groups and single large ones take turns, so that a stop leaves out neither kind
    while out or one: both += [x.pop(0) for x in (out, one) if x]
    return both
def predict(res):
    """steps 1 to 3 of wd.main, word for word: list of the properties, declarations of the editors, prediction written before any date is asked"""
    L = wd.ask("SELECT ?q (COUNT(?st) AS ?n) WHERE { ?st pq:P580 ?b . ?st pq:P582 ?e . ?s ?p ?st . ?q wikibase:claim ?p . } GROUP BY ?q ORDER BY DESC(?n)", name="list of properties", tries=6)
    N = {x["q"]: int(x["n"]) for x in L if x["q"] and re.match(r"^P\d+$", x["q"])}; res["properties with both dates"] = len(N); P = [q for q, n in N.items() if n >= 200]
    lab = {x["q"]: x["l"] for x in wd.ask('SELECT ?q ?l WHERE { ?q a wikibase:Property . ?q rdfs:label ?l . FILTER(LANG(?l) = "en") }', name="labels", tries=6) or []}
    typ = {x["q"]: x["t"] for x in wd.ask("SELECT ?q ?t WHERE { ?q wikibase:propertyType ?t . }", name="types", tries=6) or []}
    D = wd.ask("SELECT ?q ?t ?r ?sep ?status WHERE { VALUES ?t { wd:%s wd:%s } ?q p:P2302 ?c . ?c ps:P2302 ?t . ?c wikibase:rank ?r . OPTIONAL { ?c pq:P4155 ?sep . } OPTIONAL { ?c pq:P2316 ?status . } }" % (wd.SINGLE, wd.BEST), name="declarations", tries=6)
    dec, sep = collections.defaultdict(set), collections.defaultdict(set)
    for x in D:
        if x["r"] != "DeprecatedRank": dec[x["q"]].add("single" if x["t"] == wd.SINGLE else "best"); x["sep"] and sep[x["q"]].add(x["sep"])
    P.sort(key=lambda q: (q not in wd.TEN, hashlib.sha256(("kinds property 20261224" + q).encode()).hexdigest()))
    tsv = lambda head, rows: "\n".join("\t".join(re.sub(r"\s+", " ", str("" if x is None else x)) for x in r) for r in [head, *rows]) + "\n"
    pred = tsv(["property", "label", "type", "statements_with_both_dates", "declared", "separators", "predicted_safe", "known_before"], [[q, lab.get(q), typ.get(q), N[q], "+".join(sorted(dec[q])), " ".join(sorted(sep[q])), int(bool(dec[q])), "TempReason" if q in wd.TEN else "seen by year" if lab.get(q) in wd.SEEN else ""] for q in P])
    save("prediction.tsv", pred); res["prediction"] = {"sha256": hashlib.sha256(pred.encode()).hexdigest(), "written": wd.now(), "properties": len(P), "declared": sum(bool(dec[q]) for q in P)}; print("PREDICTION", json.dumps(res["prediction"]), flush=True); return pred
def main():
    res = {"start": wd.now()}
    r = wd.ask('SELECT ?l WHERE { wd:P39 rdfs:label ?l . FILTER(LANG(?l) = "en") }', url=wd.WQ, name="first question", tries=3, way=1)
    if not (r and r[0]["l"] == "position held"): save("result.json", {**res, "error": "the service does not answer", "log": wd.LOG}); sys.exit(1)
    pred = open("prediction.tsv", encoding="utf-8").read() if os.path.exists("prediction.tsv") else predict(res); L = list(csv.DictReader(pred.split("\n"), delimiter="\t", quoting=3)); done = set(json.load(open("done.json"))) if os.path.exists("done.json") else set(); N = {r["property"]: int(r["statements_with_both_dates"]) for r in L}; I = {r["property"]: r for r in L}
    P = [r["property"] for r in L if r["property"] not in done]; res.update({"prediction sha256": hashlib.sha256(pred.encode()).hexdigest(), "properties": len(P)}); G = [q for q in P if N[q] <= wd.STATEMENTS] + sorted((q for q in P if N[q] > wd.STATEMENTS), key=lambda q: N[q]); print(len(G), "properties", flush=True)
    R, arrays, ex, pairs, wait, left = [], {}, {}, {}, [], []
    official = {"fails": 0, "asked": 0, "seconds": 0.0}
    def keep(q, share, a):
        r, A, e, some = a.get(timeout=1800); pairs[q] = some; ix = wd.COLS.index; h, g = A[1::2], A[::2]
        r.update(label=I[q]["label"], type=I[q]["type"], declared=I[q]["declared"], separators=I[q]["separators"], share=share, all_statements=N[q], known_before=I[q]["known_before"], half=float(h[:, ix("still")].sum() / max(1, h[:, ix("known")].sum())) if len(A) else 0.0, rest=float(g[:, ix("still")].sum() / max(1, g[:, ix("known")].sum())) if len(A) else 0.0); R.append(r); arrays[q] = A; ex[q] = e
    def flush(last=False):
        for x in [x for x in wait if last or x[2].ready()]: wait.remove(x); keep(*x)
        save("properties.json", R)
    def one(q, url, f="", tries=2):
        """values and classes of one property; None if the service does not give them"""
        kw = dict(url=url, tries=tries, way=1 if url == wd.WQ else None); rows = wd.ask(OV % {"p": q, "f": f}, name="values " + q, **kw)
        if rows is None: return None
        cl = wd.ask(wd.CLASSES % {"p": q, "f": f}, name="classes " + q, **kw) if I[q]["type"].endswith("WikibaseItem") else []
        return None if cl is None else (rows, cl)
    def said():
        """seconds that QLever told us to wait, if its last answer was that"""
        x = wd.LOG[-1]; return wd.PAUSE.pop("s", 0) if x[2] == "qlever" and x[3] == 429 else 0
    with mp.Pool(wd.JOBS) as pool:
        put = lambda q, share, rows, cl: wait.append((q, share, pool.apply_async(work, ((q, rows, cl),))))
        row = 0
        while G and time.time() - T0 < BUDGET and row < 10:
            q = G.pop(0); share, f = wd.sample(N[q]); t = time.time(); x = one(q, wd.WQ, f); official["asked"] += 1; official["seconds"] += time.time() - t
            if x is None: row += 1; official["fails"] += 1; left.append(q); print("   nothing for", q, N[q], round(time.time() - t), "s", flush=True); time.sleep(10); continue
            row = 0; put(q, share, *x); time.sleep(1)
            if official["asked"] % 10 == 0: print(len(G), "properties left after", round(time.time() - T0), "s", flush=True); flush()
        left += G; flush(True)
    res["service"] = official
    main10 = [wd.COLS.index(c) for c in ("known", "still", "exact", "before", "noend", "same", "same_still", "other", "other_still", "filter_n", "filter_still")]
    for most in (wd.SUBJECTS, 600, 200, 60):
        np.savez(os.path.join(OUT, "subjects.npz"), cols=np.array([wd.COLS[c] for c in main10]), **{q: A[:most][:, main10] for q, A in arrays.items() if len(A)}); res["subjects saved per property"] = most
        if len(lzma.compress(open(os.path.join(OUT, "subjects.npz"), "rb").read())) < 1_300_000: break
    save("properties.json", R); ids = sorted({x for e in ex.values() for t in e for x in (t[0], t[1], t[4]) if re.match(r"^Q\d+$", str(x))} | {x for e in pairs.values() for t in e for x in t[3:5] if re.match(r"^Q\d+$", str(x))}); name = {}
    for i in range(0, len(ids), 900):
        for x in wd.ask('SELECT ?i ?l WHERE { VALUES ?i { %s } ?i rdfs:label ?l . FILTER(LANG(?l) = "en") }' % " ".join("wd:" + x for x in ids[i:i + 900]), name="labels", tries=4, url=wd.WQ, way=1) or []: name[x["i"]] = x["l"]
    rest = [x for x in ids if x not in name]
    for i in range(0, len(rest), 900):
        for x in wd.ask('SELECT ?i ?l WHERE { VALUES ?i { %s } ?i rdfs:label ?l . FILTER(LANG(?l) = "mul") }' % " ".join("wd:" + x for x in rest[i:i + 900]), name="labels, all languages", tries=4, url=wd.WQ, way=1) or []: name[x["i"]] = x["l"]
    tsv = lambda head, rows: "\n".join("\t".join(re.sub(r"\s+", " ", str("" if x is None else x)) for x in r) for r in [head, *rows]) + "\n"
    save("examples.tsv", tsv(["property", "label", "subject", "old value", "old begins", "old ends", "new value", "new begins", "new ends", "months of overlap"], [[q, I[q]["label"], name.get(t[0], t[0]), name.get(t[1], t[1]), "-".join(map(str, t[2])), "-".join(map(str, t[3])), name.get(t[4], t[4]), "-".join(map(str, t[5])), "-".join(map(str, t[6])) if t[6] else "", t[7]] for q, e in ex.items() for t in e]))
    # the test of the plan, exactly as in wd.main
    good = [r for r in R if r["with two dated values"] >= 100 and r["known"] >= 50]; new = [r for r in good if r["p"] not in wd.TEN]; res["properties in the test"] = len(new)
    for k, S in (("all but the ten of TempReason", new), ("only properties whose rate nobody here had seen", [r for r in new if not r["known_before"]]), ("mostly about persons", [r for r in new if r["human"] >= .5]), ("declared with a date as separator, against the rest", [{**r, "declared": r["declared"] if set(r["separators"].split()) & {"P580", "P582", "P585"} else ""} for r in new])):
        if len(S) > 3 and len({bool(r["declared"]) for r in S}) == 2: res[k] = {"properties": len(S), "declared": sum(r["declared"] != "" for r in S), "share with at most 3 percent wrong, declared": round(float(np.mean([r["still"] / r["known"] <= .03 for r in S if r["declared"]])), 4), "share with at most 3 percent wrong, not declared": round(float(np.mean([r["still"] / r["known"] <= .03 for r in S if not r["declared"]])), 4), **wd.summary(S)}
    res["ten"] = {r["p"]: r for r in R if r["p"] in wd.TEN}
    cnt = {r["p"]: r for r in R}; save("pairs_for_the_model.tsv", tsv(["property", "label", "declared", "subject", "old_value", "new_value", "old_begins", "old_ends", "new_begins", "truth", "classes", "facts_of_the_subject", "pairs_still_true_in_the_sample", "pairs_in_the_sample"],
         [[q, I[q]["label"], I[q]["declared"], t[2], name.get(t[3], t[3]), name.get(t[4], t[4]), t[5], t[6], t[7], t[1], t[8], t[9], cnt[q]["still"], cnt[q]["known"]] for q, e in pairs.items() if cnt[q]["known"] >= 50 and cnt[q]["with two dated values"] >= 100 for t in e]))
    save("requests.tsv", tsv(["time", "what", "service", "status", "bytes", "seconds", "sha256_16"], wd.LOG)); res.update({"properties counted": len(R), "left out": left, "requests": len(wd.LOG), "answers 429": sum(x[3] == 429 for x in wd.LOG), "seconds": round(time.time() - T0), "end": wd.now()}); save("result.json", res); print(json.dumps(res))
if __name__ == "__main__": main()
