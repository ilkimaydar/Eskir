"""The account of the manuscript tried on published answers (PLAN_PUB2.md): StaleBench, github.com/thenexuslab/stalebench-release 724fccc1ec4c (code Apache-2.0,
data CC0). Two losses of a reading model and two rates from labels say how much a memory gains against "store everything, search by similarity"; the
published verdicts show whether that is right. Every question asks for the present state. No model runs here; the files of others are only read.
Usage: python3 -B published_account.py <folder results> <folder release> <their file templama.py> <out folder> [--boot 10000]
results: stalebench_sysreader_*.json and one *.contexts.json (check of the order of the facts and of the replaced values);
release: queries, key, statements (anchored, test) and llm_cache.jsonl.gz; templama.py: only the sentence patterns are read out of it as text"""
import argparse
import csv
import glob
import gzip
import json
import os
import re
import sys
import unicodedata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from account_mem11 import parts                                             # noqa: E402
from memeval.scoring import contains                                        # noqa: E402

BASE, CLEAN = "cosine-rag", "keep-latest-oracle"
LADDER = {BASE, "time-rerank", "reconsolidation", "lexical-key", "fuzzy-key", "fuzzy-rw-key", CLEAN}
OVERWRITE = ("reconsolidation", "lexical-key", "fuzzy-key", "fuzzy-rw-key")
NAMING = {"anchored": "full names", "anchor_free": "short forms"}
LATE = ("read_keyed_collapsed", "read_keyed_oldest")                         # one memory per entity, chosen when the question is asked
SEEN = "qwen2.5:14b"                                                          # its averages on the systems with full names stand in the README
LISTS = {"current alone": "c", "both, current first": "co", "both, outdated first": "oc", "outdated alone": "o"}
BOTH = ("both, current first", "both, outdated first")


# ---- the release's own answer rule (stalebench/reader.py), written again
def norm(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return " ".join(w for w in re.sub(r"[^\w\s]", " ", s.lower()).split() if w not in {"the", "a", "an", "of", "for"})


def names(text, value):
    a, v = norm(text), norm(value)
    return bool(a and v) and (v in a or (len(a) >= 4 and v.startswith(a) and v[len(a):len(a) + 1] in ("", " ")))


def verdict(answer, gold, old):
    g, o = names(answer, gold), any(names(answer, v) for v in old if v != gold)
    return "right" if g and not o else "outdated" if o and not g else "both" if g else "other"


# ---- the systems track: state of every list and verdict of every answer
def load(folder):
    rows, dup = {}, [0, 0]
    for f in sorted(glob.glob(os.path.join(folder, "stalebench_sysreader_*.json"))):
        tag = os.path.basename(f)[len("stalebench_sysreader_"):-len(".json")]
        for naming, cell in json.load(open(f, encoding="utf-8"))["by_config"].items():
            for pol, arms in cell.items():
                for arm, a in arms.items():
                    rec = a["retrieval_records"]
                    st = np.array(["lost" if not r["current@5_text"] else "both" if r["contamination@5_text"] else "clean" for r in rec])
                    for reader, x in a["readers"].items():
                        ok = np.array([r["correct"] for r in x["records"]], float)
                        k = (NAMING.get(naming, naming), pol if pol in LADDER else f"{pol} | {tag}", arm, reader)
                        if k in rows:                                        # the seven rules stand in every file
                            dup[0] += 1; dup[1] += int((rows[k]["right"] != ok).sum() + (rows[k]["state"] != st).sum())
                        else:
                            rows[k] = {"right": ok, "state": st, "top": np.array([r["current@1_text"] for r in rec], float), "failed": x.get("n_failed", 0)}
    return rows, dup


def group(policy, arm):
    if policy == CLEAN:
        return "labels"
    if policy == BASE and arm == "as_is":
        return "base"
    if arm in LATE:
        return "when asked"
    if arm == "valid_first" or arm == "as_is" and (policy in OVERWRITE or policy not in LADDER):
        return "tested"
    return "order only"


# ---- losses from small made lists
def patterns(path):
    """{relation: sentence patterns with {s} and {v}} read as text out of the release's templama.py"""
    t = open(path, encoding="utf-8").read()
    return {m[1]: re.findall(r'"([^"\n]*\{v\}[^"\n]*)"', m[2]) for m in re.finditer(r'"(P\d+)": \{(.*?)"questions"', t, re.S)}


def value_of(text, subject, pats):
    for p in pats:
        a, b = p.split("{v}")
        m = re.fullmatch(re.escape(a.replace("{s}", subject)) + "(.+)" + re.escape(b.replace("{s}", subject)), text)
        if m:
            return m[1]
    return None


def facts_of(release, pats):
    rd = lambda n: [json.loads(x) for x in open(os.path.join(release, n + ".jsonl"), encoding="utf-8")]        # noqa: E731
    S, out = {s["id"]: s for s in rd("statements_anchored_test")}, []
    for q, k in zip(rd("queries_anchored_test"), rd("key_anchored_test")):
        assert q["query_id"] == k["query_id"]
        now = set(k["current_ids"]); vals = {x: value_of(S[x]["text"], k["subject"], pats[q["relation"]]) for x in k["fact_ids"]}
        cur, old = [x for x in k["fact_ids"] if x in now][-1:], [x for x in k["fact_ids"] if x not in now][-1:]
        out.append({"question": q["question"], "gold": k["gold_value"], "old": [v for v in dict.fromkeys(vals[x] for x in k["fact_ids"]) if v and v != k["gold_value"]], "unread": sum(v is None for v in vals.values()),
                    "c": S[cur[0]], "o": S[old[0]] if old else None})
    return out


def made_lists(facts, cache, dates):
    """{(reader, list): {fact: verdict}}: the lists with one or two statements are rebuilt from the released statements and looked up in the cache"""
    out, miss, same = {}, {}, [0, 0]
    for i, f in enumerate(facts):
        for name, code in LISTS.items():
            if "o" in code and f["o"] is None:
                continue
            text = "\n".join(f"{n}. " + (f"[{f[x]['year']}] " if dates else "") + f[x]["text"] for n, x in enumerate(code, 1))
            p = f"Memories:\n{text}\n\nQuestion: {f['question']}\nAnswer using only the memories above. Reply with the answer only, no explanation."
            for m in cache:
                a = cache[m].get(p)
                if a is None:
                    miss[f"{m} | {name}"] = miss.get(f"{m} | {name}", 0) + 1; continue
                out.setdefault((m, name), {})[i] = v = verdict(a, f["gold"], f["old"])
                ours = contains(a, f["gold"]) and not any(contains(a, x) for x in f["old"])                # value match of our study
                same[0] += ours == (v == "right"); same[1] += 1
    return out, miss, same


def loss(L, reader, ids, a, b):
    """right(a) - right(b) for every fact that has both; a, b: names of lists, or tuples whose mean is taken"""
    tup = lambda x: (x,) if isinstance(x, str) else x                          # noqa: E731
    ids = [i for i in ids if all(i in L.get((reader, x), {}) for x in tup(a) + tup(b))]
    get = lambda x, i: float(np.mean([L[reader, y][i] == "right" for y in tup(x)]))                           # noqa: E731
    return np.array([get(a, i) - get(b, i) for i in ids])


def ci(v, rng, boot=10000):
    v = np.asarray(v, float)
    if not len(v):
        return None
    m = v[rng.integers(0, len(v), (boot, len(v)))].mean(1)
    return {"value": round(float(v.mean()), 4), "ci": [round(float(np.quantile(m, u)), 4) for u in (0.025, 0.975)], "n": len(v)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("results"); a.add_argument("release"); a.add_argument("patterns"); a.add_argument("out"); a.add_argument("--boot", type=int, default=10000)
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(20261224)
    rows, dup = load(a.results)
    readers = sorted({k[3] for k in rows}); namings = [x for x in NAMING.values() if any(k[0] == x for k in rows)]
    n = len(next(iter(rows.values()))["right"])
    facts = facts_of(a.release, patterns(a.patterns)); others = range(n, len(facts))
    R = {"source": "github.com/thenexuslab/stalebench-release 724fccc1ec4c", "rows": len(rows), "facts": n, "readers": readers, "rows of the seven rules in several files, entries that differ": dup, "answers that failed": sum(v["failed"] for v in rows.values()),
         "facts of the release": len(facts), "statements whose value was not read": sum(f["unread"] for f in facts)}
    for f in glob.glob(os.path.join(a.results, "*.contexts.json"))[:1]:
        c = json.load(open(f, encoding="utf-8"))
        R["check of the order of the facts (" + os.path.basename(f) + ")"] = {"same current value": sum(x == y["gold"] for x, y in zip(c["gold"], facts)), "same replaced values": sum(set(x) == set(y["old"]) for x, y in zip(c["stale_values"], facts)), "of": len(c["gold"])}
    cache = {}
    with gzip.open(os.path.join(a.release, "llm_cache.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); cache.setdefault(r["model"], {})[r["prompt"]] = r["text"]
    R["cache, entries by model"] = {m: len(v) for m, v in cache.items()}
    made = {}
    for dates in (False, True):
        L, miss, same = made_lists(facts, cache, dates); made[dates] = L; every = range(len(facts))
        R["made lists, " + ("dates printed" if dates else "no dates")] = {"prompts not in the cache": miss, "our value match gives the same verdict": same, "by reader": {
            m: {**{x: ci([v == "right" for v in L[m, x].values()], rng) for x in LISTS if (m, x) in L}, "outdated answers when both are shown": ci([v == "outdated" for x in BOTH for v in L.get((m, x), {}).values()], rng),
                "b": ci(loss(L, m, every, "current alone", BOTH), rng), "b, current first": ci(loss(L, m, every, "current alone", BOTH[0]), rng), "b, outdated first": ci(loss(L, m, every, "current alone", BOTH[1]), rng), "c1": ci(loss(L, m, every, BOTH, "outdated alone"), rng),
                "b, facts outside the systems track": ci(loss(L, m, others, "current alone", BOTH), rng), "c1, facts outside the systems track": ci(loss(L, m, others, BOTH, "outdated alone"), rng)} for m in sorted({k[0] for k in L})}}
    A = {}
    for m in readers:
        b, c1 = loss(made[False], m, others, "current alone", BOTH), loss(made[False], m, others, BOTH, "outdated alone")
        if len(b) and len(c1):
            A[m] = (max(0.0, float(b.mean())), max(0.0, float(c1.mean())))
    R["losses (A), b and c1"] = {m: [round(x, 4) for x in v] for m, v in A.items()}

    cells, X = [], []                                                         # one cell: design x naming x reader; one column: fact
    for (nam, pol, arm, m), v in sorted(rows.items()):
        g = group(pol, arm)
        if g in ("base", "labels"):
            continue
        base, clean = rows[nam, BASE, "as_is", m], rows[nam, CLEAN, "as_is", m]
        c = base["state"] == "both"
        X.append({"count": c, "d": (v["right"] - base["right"]) * c, "f": (v["state"] == "clean") & c, "h": (v["state"] == "lost") & c, "b": (clean["right"] - base["right"]) * c, "r": base["right"] * c, "top": v["top"] * c, "mix": (v["state"] == "both") & c, "right": v["right"] * c})
        cells.append({"group": g, "design": pol, "arm": arm, "naming": nam, "reader": m, "unseen": nam == "short forms" or (m != SEEN and pol not in LADDER)})
    M = {k: np.array([x[k] for x in X], float) for k in X[0]}
    at = {(c["reader"], c["naming"]): i for i, c in enumerate(cells)}

    def rates(W):                                                             # W: draws x facts -> draws x cells
        k = np.maximum(W @ M["count"].T, 1e-9)
        return {x: (W @ M[x].T) / k for x in ("d", "f", "h", "top", "mix", "right")}

    def own(W):                                                               # losses (B) by draw and reader, both namings together
        o = {}
        for r in readers:
            ix = [at[r, nam] for nam in namings if (r, nam) in at]; k = np.maximum(sum(W @ M["count"][i] for i in ix), 1e-9)
            o[r] = (np.maximum(sum(W @ M["b"][i] for i in ix) / k, 0), sum(W @ M["r"][i] for i in ix) / k)
        return o

    def pred(q, los):
        return np.stack([los[c["reader"]][0] * q["f"][:, i] - los[c["reader"]][1] * q["h"][:, i] for i, c in enumerate(cells)], 1)

    full, pa = rates(np.ones((1, n))), None
    if set(A) >= set(readers):
        pa = pred(full, A)[0]
    H = (np.argsort(rng.random((a.boot, n)), 1) < n // 2).astype(float)       # halves of the facts
    q2 = rates(1 - H); pb = pred(q2, own(H))
    boot = rates(np.stack([np.bincount(x, minlength=n) for x in rng.integers(0, n, (a.boot, n))]).astype(float))["d"]
    for i, c in enumerate(cells):
        k = M["count"][i] > 0
        c.update({"n": int(k.sum()), "p1": round(float(full["f"][0, i]), 4), "p2": round(float(full["h"][0, i]), 4), "right": round(100 * float(full["right"][0, i]), 1), "measured": round(100 * float(full["d"][0, i]), 1), "low": round(100 * float(np.quantile(boot[:, i], 0.025)), 1), "high": round(100 * float(np.quantile(boot[:, i], 0.975)), 1),
                  "predicted (B), mean of the halves": round(100 * float(pb[:, i].mean()), 1)})
        if pa is not None:
            p = parts(M["d"][i][k], M["f"][i][k], M["h"][i][k], float(pa[i]), float(M["b"][i][k].mean()), float(M["r"][i][k].mean()))
            c.update({"predicted (A)": round(100 * float(pa[i]), 1), "error (A)": round(100 * float(full["d"][0, i] - pa[i]), 1), **{x: round(100 * y, 1) for x, y in p.items() if x != "losses and covariance"}})

    def test(sel):
        ix = [i for i, c in enumerate(cells) if sel(c)]
        if not ix:
            return None
        meas = full["d"][0, ix]; zero, chance = float(np.abs(meas).mean()), float(np.abs(boot[:, ix] - meas).mean())
        o = {"cells": len(ix), "designs": len({(cells[i]["design"], cells[i]["arm"]) for i in ix}), "error of 'nothing changes'": round(100 * zero, 2), "error by chance alone": round(100 * chance, 2)}
        if pa is not None:
            e, rk = float(np.abs(meas - pa[ix]).mean()), lambda v: np.argsort(np.argsort(v)).astype(float)
            r2 = lambda u, v: round(float(np.corrcoef(u, v)[0, 1]), 3) if len(ix) > 2 and u.std() and v.std() else None      # noqa: E731
            o["(A) losses from other facts"] = {"error": round(100 * e, 2), "ratio": round(e / max(zero, 1e-9), 3), "correlation": r2(meas, pa[ix]), "rank correlation": r2(rk(meas), rk(pa[ix])), "holds": e <= zero / 2,
                                                   "mean absolute part": {k: round(float(np.mean([abs(cells[i][k]) for i in ix])), 2) for k in ("losses", "covariance", "other changes")}, "mean covariance": round(float(np.mean([cells[i]["covariance"] for i in ix])), 2)}
        e, z = np.abs(q2["d"][:, ix] - pb[:, ix]).mean(1), np.abs(q2["d"][:, ix]).mean(1)
        o["(B) losses from one half, score on the other"] = {"error": round(100 * float(e.mean()), 2), "of 'nothing changes' there": round(100 * float(z.mean()), 2), "ratio": round(float(e.mean() / max(z.mean(), 1e-9)), 3), "holds": bool(e.mean() <= z.mean() / 2)}
        o["too small to test"] = zero < 2 * chance
        return o

    R["P1"] = {"unseen cells, first list (decides)": test(lambda c: c["group"] == "tested" and c["unseen"]), "all cells, first list": test(lambda c: c["group"] == "tested"), "systems only, unseen": test(lambda c: c["group"] == "tested" and c["unseen"] and c["design"] not in LADDER),
               **{f"first list, {r}, {nam}": test(lambda c, r=r, nam=nam: c["group"] == "tested" and (c["reader"], c["naming"]) == (r, nam)) for r in readers for nam in namings},
               "one memory per entity, when asked": test(lambda c: c["group"] == "when asked"), "order only (the account says about 0)": test(lambda c: c["group"] == "order only")}
    P2, one = {}, np.zeros((a.boot, 1))                                        # choice on one half, score on the other; first column: store everything
    for r, nam in at:
        ix = [i for i, c in enumerate(cells) if c["group"] in ("tested", "when asked") and (c["reader"], c["naming"]) == (r, nam)]
        if not ix:
            continue
        add = lambda x, first=one: np.concatenate([first, x[:, ix]], 1)      # noqa: E731
        m2, j = add(q2["d"]), at[r, nam]; best = m2.max(1)
        top0 = ((1 - H) @ (rows[nam, BASE, "as_is", r]["top"] * M["count"][j]) / np.maximum((1 - H) @ M["count"][j], 1e-9))[:, None]
        pick = {"by the account": add(pb).argmax(1), "store everything": np.zeros(a.boot, int), "best current value at rank 1": add(q2["top"], top0).argmax(1), "fewest mixed lists": add(q2["mix"], one + 1).argmin(1)}
        if pa is not None:
            pick["by the account, losses from other facts"] = add(pred(q2, A)).argmax(1)
        name = ["store everything"] + [f"{cells[i]['design']} / {cells[i]['arm']}" for i in ix]; often = np.bincount(pick["by the account"], minlength=len(name))
        P2[f"{r}, {nam}"] = {"designs": len(name), "regret, points": {k: [round(100 * float((best - m2[np.arange(a.boot), v]).mean()), 2), [round(100 * float(np.quantile(best - m2[np.arange(a.boot), v], u)), 2) for u in (0.025, 0.975)]] for k, v in pick.items()},
                             "taken most often by the account": [name[often.argmax()], round(float(often.max() / a.boot), 3)], "best in truth, all facts": name[int(np.concatenate([[0.0], full["d"][0, ix]]).argmax())]}
    R["P2"] = {**P2, "mean regret by the account": round(float(np.mean([v["regret, points"]["by the account"][0] for v in P2.values()])), 2)}
    P3 = {}                                                                    # the same name test on arrival and when asked
    for r, nam in at:
        u, v = (nam, "fuzzy-rw-key", "as_is", r), (nam, BASE, "read_keyed_collapsed", r)
        if u in rows and v in rows:
            P3[f"{r}, {nam}"] = ci(rows[v]["right"] - rows[u]["right"], rng, a.boot)
    R["P3, when asked minus on arrival"] = {**P3, "inside 5 points": all(-0.05 <= v["ci"][0] and v["ci"][1] <= 0.05 for v in P3.values()) if P3 else None}
    with open(os.path.join(a.out, "published_account.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for c in cells for k in c))); w.writeheader(); w.writerows(sorted(cells, key=lambda c: (c["group"], c["reader"], c["naming"], c["design"], c["arm"])))
    json.dump(R, open(os.path.join(a.out, "published_account.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(R, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
