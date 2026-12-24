"""PUB3, after the look (not planned). Three questions the numbers raised; nothing here decides Q1 to Q3. No text of a case is printed.
1. Do the notes say themselves which one is newer? b of the ten models with and without a word of change or a date in the two notes (word list below).
2. What does each design of MemFSM do to the lists, for the two groups of past questions: "asks for the first value" and "the old value holds again" (a passing exception has ended)?
3. The loss of a hidden older note for the second group alone (c' of THEORY.md, section 4), and for the 50 questions about the replaced value that the authors made (GPT-4o mini only).
Usage: python3 -B published_validmem_more.py <folder of the release> <out.json>"""
import collections
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import published_validmem as P                                             # noqa: E402

DATE = re.compile(r"\bday[_ ]?\d+|\d{4}-\d{2}|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b|\b\d{1,2}/\d{1,2}\b", re.I)
WORD = re.compile(r"\bnow\b|\bnew\b|\bnewly\b|\bcurrent(?:ly)?\b|\bswitch|\bchang|\bmov(?:ed|ing)\b|\bno longer\b|\binstead\b|\breplac|\bupdat|\brecent|\blatest\b|\bfrom .* to\b|\bupgrad|\bmigrat|\bstarted\b|\bstopp|\bused to\b|\bpreviously\b|\bformerly\b|\banymore\b", re.I)


def main(root, out):
    d = P.read(root, "data/validmem/validmem.json"); lab = P.labels(d); L, _, route = P.lists_of(root); V, _ = P.verdicts(root)
    text, sub = {m["mem_id"]: m["description"] for m in d["memories"]}, {c["id"]: c["subcategory"] for c in d["cases"]}
    rng, O = np.random.default_rng(1), {}
    strict = [i for i in lab if lab[i]["strict"]]
    got = lambda i, y: P.move(lab[i], L["A"][i], L[y][i])                    # noqa: E731
    g = lambda ids: np.array([[V[P.MAIN, m][i][1] - V[P.MAIN, m][i][0] for i in ids] for m in P.MODELS])   # noqa: E731
    # 1
    ids = [i for i in strict if lab[i]["kind"] == "now" and got(i, "D") == (True, "freed")]
    cue = np.array([any(WORD.search(text[x]) or DATE.search(text[x]) for x in lab[i]["need"] | lab[i]["old"]) for i in ids])
    G = g(ids)
    for name, mask in (("all", np.ones(len(ids), bool)), ("a word of change or a date in one of the two notes", cue), ("neither", ~cue)):
        q = G[:, mask]; b = q.mean(0)[rng.integers(0, q.shape[1], (10000, q.shape[1]))].mean(1)
        O.setdefault("b, mean over the ten models", {})[name] = {"value": round(float(q.mean()), 3), "interval": [round(float(x), 3) for x in np.quantile(b, (.025, .975))], "n": int(mask.sum()), "smallest and largest model": [round(float(q.mean(1).min()), 3), round(float(q.mean(1).max()), 3)]}
    A = np.array([[V[P.MAIN, m][i][0] for i in ids] for m in P.MODELS]).sum(0)
    O["both notes shown: questions that all ten models miss, that none misses, all"] = [int((A == 0).sum()), int((A == len(P.MODELS)).sum()), len(ids)]
    # 2
    group = lambda i: lab[i]["kind"] if lab[i]["kind"] != "past" else "past, asks for the first value" if sub[i] == "historical_query" else "past, the old value holds again"   # noqa: E731
    for y in "BCDE":
        t = collections.defaultdict(collections.Counter)
        for i in strict:
            c, s = got(i, y)
            if c:
                t[group(i)][s] += 1
        O.setdefault("what each design does to the lists", {})[y] = {k: dict(v) for k, v in sorted(t.items())}
    O["classes of their router"] = {k: dict(collections.Counter(route[i] for i in strict if group(i) == k)) for k in sorted({group(i) for i in strict})}
    # 3
    ids = [i for i in strict if group(i) == "past, the old value holds again" and got(i, "D") == (True, "hidden")]
    G = -g(ids)
    O["c', the old value holds again and its note is hidden"] = {P.MODELS[m]: P.ci(G[j], rng, 10000) for j, m in enumerate(P.MODELS)}
    his = P.read(root, "results/validmem/historical_recall_partA.json")["per_case"]
    c = np.array([float(x["A_correct"]) - float(x["D_correct"]) for x in his])
    gone = np.array([bool(lab[x["id"]]["old"] & set(L["A"][x["id"]])) and not lab[x["id"]]["old"] & set(L["D"][x["id"]]) for x in his])
    O["c, their 50 questions about the replaced value, GPT-4o mini"] = {"older note hidden by D": P.ci(c[gone], rng, 10000), "not hidden": P.ci(c[~gone], rng, 10000)}
    json.dump(O, open(out, "w"), indent=1)
    print(json.dumps(O, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
