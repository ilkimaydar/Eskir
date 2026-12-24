"""What outdated and missing facts cost gpt-4o-mini and gpt-4o in real lists, from published contexts and answers (no model runs here).
Source: result files of Fortunate Recall for LongMemEval (arXiv 2609.10413, Zenodo record 20067778, CC BY 4.0), read by MEM-17e: for every question the
facts in front of the reader (first 200 characters, session date beside each, in the order of their score), the answer and the verdict of the
published judge (gpt-4o-2024-08-06). Facts were written by GPT-4.1-mini, answers by gpt-4o-mini, in the files with "gpt4o" by gpt-4o. Way of counting:
PLAN_MEM17e.md, hashed before the data were seen (it named GPT-4.1-mini as the reader; the code says gpt-4o-mini).
Usage: python3 -B published_states.py <executed MEM-17e notebook> <longmemeval_oracle.json> <out.json>"""
import base64
import gzip
import hashlib
import itertools
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "published_rules"), os.path.join(os.path.dirname(HERE), "published_rules", "plugins")]
from memeval.datasets import _labels, longmemeval                     # noqa: E402
from memeval.scoring import contains                                  # noqa: E402
from memeval.text import words                                        # noqa: E402
from published_stores import content, sentences                       # noqa: E402
from qtime import sets as QS                                          # noqa: E402

RUNS = {"evidence sessions, with its rules": "frbank_longmemeval_results.json", "evidence sessions, without its rules": "longmemeval_no_lifecycle_results.json", "evidence sessions and 5 others": "frbank_longmemeval_results_inject5_seed42.json",
        "whole histories, version 1": "frbank_longmemeval_s_results.json", "whole histories, version 2": "frbank_longmemeval_s_results_v2.json", "whole histories, version 2, other prompt": "frbank_longmemeval_s_results_v2_prompt2.json",
        **{f"whole histories, version 2, repetition {i}": f"frbank_longmemeval_s_results_v2.multirun_{i}.json" for i in range(1, 11)},
        "whole histories, version 2, gpt-4o": "frbank_longmemeval_s_results_gpt4o.json", "whole histories, version 2, other prompt, gpt-4o": "frbank_longmemeval_s_results_v2_prompt2_gpt4o.json"}
BOOT = 10000


def pieces(path):
    P = {}
    for c in json.load(open(path, encoding="utf-8"))["cells"]:
        for o in c.get("outputs", []):
            for m in re.finditer(r"===PIECE shown (\d+)/(\d+)\n(.*?)\n===END", "".join(o.get("text", [])), re.S):
                P[int(m[1])] = (int(m[2]), m[3])
    assert P and len(P) == next(iter(P.values()))[0]
    return json.loads(gzip.decompress(base64.b64decode("".join(P[i][1] for i in sorted(P)))))


def loss(rows, first, second, rng):
    """Mean of accuracy(first state) - accuracy(second state). rows: question -> list of (state, right). Across questions and inside questions."""
    A = {s: {q: float(np.mean([r for t, r in v if t == s])) for q, v in rows.items() if any(t == s for t, _ in v)} for s in (first, second)}
    out = {"questions": [len(A[first]), len(A[second])], "contexts": [sum(t == s for v in rows.values() for t, _ in v) for s in (first, second)]}
    if min(out["questions"]) >= 5:
        qs = sorted(set(A[first]) | set(A[second])); W = rng.multinomial(len(qs), [1 / len(qs)] * len(qs), BOOT).astype(float)
        f = lambda s: (np.array([A[s].get(q, 0.0) for q in qs]), np.array([float(q in A[s]) for q in qs]))                  # noqa: E731
        (x, a), (y, b) = f(first), f(second)
        d = (W @ (x * a)) / np.maximum(W @ a, 1e-9) - (W @ (y * b)) / np.maximum(W @ b, 1e-9)
        out.update({"accuracy": [round(float((x * a).sum() / a.sum()), 4), round(float((y * b).sum() / b.sum()), 4)], "across questions": [round(float((x * a).sum() / a.sum() - (y * b).sum() / b.sum()), 4), [round(float(np.quantile(d, u)), 4) for u in (0.025, 0.975)]]})
    elif min(out["questions"]) > 0:
        out["accuracy, too few questions for an interval"] = [round(float(np.mean(list(A[s].values()))), 4) for s in (first, second)]
    both = sorted(set(A[first]) & set(A[second]))
    if len(both) >= 5:
        d = np.array([A[first][q] - A[second][q] for q in both]); m = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
        out["inside questions"] = [round(float(d.mean()), 4), [round(float(np.quantile(m, u)), 4) for u in (0.025, 0.975)], len(both)]
    else:
        out["inside questions"] = f"too few questions in both states ({len(both)})"
    return out


def main():
    X = pieces(sys.argv[1])
    D, Q = longmemeval(sys.argv[2])
    TS = QS.longmemeval_set(D, Q, {k: v["kind"] for k, v in _labels(None).items()})
    by = {q.qid: q for q in TS.Q if q.qid not in TS.made}
    turn = {q.qid: {t.tid: t.text for s in D[q.did].sessions for t in s.turns} for q in by.values()}
    say = {}
    for i, q in by.items():
        say[i] = {"needed": (q.gold_aliases or (q.gold,), [content(sentences(turn[i][t], q.gold_aliases or (q.gold,))) for t in q.ids("current") if t in turn[i]]),
                  "old": (q.outdated_values or q.future_values, [content(sentences(turn[i][t], q.outdated_values or q.future_values)) for t in (*q.ids("superseded"), *q.ids("future")) if t in turn[i]])}
    memo = {}

    def shows(i, what, f):
        k = (i, what, f)
        if k not in memo:
            vals, ws = say[i][what]
            t = X["facts"][f]
            memo[k] = any(contains(t, v) for v in vals) and any(len(content(t) & w) >= 2 for w in ws)
        return memo[k]
    C = []                                                                    # (reader, run, question, kind, needed shown, other value shown, value match, their verdict)
    for run, f in RUNS.items():
        rows = X["runs"].get(f"LongMemEval/data/frbank_artifacts/{f}/per_question", [])
        for i, hit, ans, facts in rows:
            if i in by:
                C.append(("gpt-4o" if "gpt4o" in f else "gpt-4o-mini", run, i, TS.kind[i], any(shows(i, "needed", x) for x in facts), any(shows(i, "old", x) for x in facts), bool(TS.right(by[i], ans)) if ans.strip() else None, bool(hit)))      # two files keep verdicts but no answers
    R = {"source": "zenodo.org/records/20067778, notebook MEM-17e_fr_shown", "contexts": len(C), "files without answers (verdict only)": sorted({c[1] for c in C if c[6] is None}), "value match equals the published verdict": [sum(c[6] == c[7] for c in C if c[6] is not None), sum(c[6] is not None for c in C)], "losses": {}, "states": {}}
    print(R["contexts"], "contexts; value match and published verdict agree on", R["value match equals the published verdict"])
    rng = np.random.default_rng(20261224)
    for reader, score in itertools.product(("gpt-4o-mini", "gpt-4o"), (("value match", 6), ("their verdict", 7))):
        rows = defaultdict(lambda: defaultdict(list))
        for c in C:
            if c[0] == reader and c[score[1]] is not None:
                rows[c[3]][c[2]].append(((c[4], c[5]), c[score[1]]))
        one = lambda v, g: {q: [(g(*s), r) for s, r in z] for q, z in v.items()}                                      # noqa: E731
        L = {"b: present, needed shown, without against with an outdated fact": loss(rows["now"], (True, False), (True, True), rng), "c1: present, outdated shown, with against without the needed fact": loss(rows["now"], (True, True), (False, True), rng),
             "present, needed fact missing altogether against shown alone": loss(rows["now"], (True, False), (False, False), rng), "c0: single facts, with against without the needed fact": loss(one(rows["other"], lambda n, o: n), True, False, rng),
             "c: earlier value, with against without the older fact": loss(one(rows["past"], lambda n, o: n), True, False, rng)}
        R["losses"][f"{reader}, {score[0]}"] = L
        print(f"\n{reader}, {score[0]}")
        for k, v in L.items():
            print("  %-74s %s" % (k, v))
    for run in RUNS:
        n = [c for c in C if c[1] == run and c[3] == "now"]
        if n:
            R["states"][run] = {"present questions": len(n), "needed alone": sum(c[4] and not c[5] for c in n), "needed and outdated": sum(c[4] and c[5] for c in n), "outdated alone": sum(c[5] and not c[4] for c in n), "neither": sum(not c[4] and not c[5] for c in n), "right for the published judge": sum(c[7] for c in n), "right by value match": None if n[0][6] is None else sum(c[6] for c in n)}
    alike = lambda x, y: len(x & y) >= 0.6 * max(1, len(x | y))                                                        # noqa: E731  # share of common words
    for run in R["states"]:
        shown = [[set(words(X["facts"][f])) for f in facts] for i, _, _, facts in X["runs"][f"LongMemEval/data/frbank_artifacts/{RUNS[run]}/per_question"] if i in by and TS.kind[i] == "now"]
        R["states"][run].update({"facts shown, mean": round(float(np.mean([len(t) for t in shown])), 2), "of them near copies of an earlier line": round(float(np.mean([sum(any(alike(t[i], t[j]) for j in range(i)) for i in range(len(t))) for t in shown])), 2)})
    print("\nstates of the present questions:"); [print("  %-54s %s" % (k, v)) for k, v in R["states"].items() if "repetition" not in k or k.endswith(" 1")]
    # does the state explain the change between two versions? losses from one half of the questions, prediction for the other half
    half = lambda i: int(hashlib.sha256(("20261224" + i).encode()).hexdigest(), 16) % 2                                # noqa: E731
    at = {(c[1], c[2]): c for c in C}
    R["change between two versions, points"] = {}
    for score, col in (("value match", 6), ("their verdict", 7)):
        names = [r for r in RUNS if "gpt-4o" not in r and any(c[1] == r and c[col] is not None for c in C)]
        rows = []
        for a, b in itertools.combinations(names, 2):
            rep = all("version 2" in x and "other prompt" not in x for x in (a, b))
            for h in (0, 1):
                m = {}
                for k in ("now", "other"):                                        # accuracy by state on the other half, every question once per state
                    s = defaultdict(lambda: defaultdict(list))
                    for c in C:
                        if c[0] == "gpt-4o-mini" and c[3] == k and half(c[2]) != h and c[col] is not None:
                            s[(c[4], c[5]) if k == "now" else c[4]][c[2]].append(c[col])
                    m[k] = {t: float(np.mean([np.mean(z) for z in v.values()])) for t, v in s.items() if len(v) >= 5}
                for k in ("now", "other"):
                    st = lambda r, i: (at[r, i][4], at[r, i][5]) if k == "now" else at[r, i][4]                             # noqa: E731
                    qs = [i for i in by if TS.kind[i] == k and half(i) == h and (a, i) in at and (b, i) in at and st(a, i) in m[k] and st(b, i) in m[k]]
                    if len(qs) >= 10:
                        rows.append((rep, k, float(np.mean([m[k][st(b, i)] - m[k][st(a, i)] for i in qs])), float(np.mean([at[b, i][col] - at[a, i][col] for i in qs]))))
        for rep, k in itertools.product((False, True), ("now", "other")):
            v = [(p, m) for r, kk, p, m in rows if r == rep and kk == k]
            if v:
                p, m = (np.array(z) for z in zip(*v))
                x = R["change between two versions, points"][f"{score}, " + ("two repetitions of one version" if rep else "two different versions") + (", present questions" if k == "now" else ", single facts")] = {"pairs of runs and halves": len(v), "mean absolute change": round(100 * float(np.abs(m).mean()), 2), "error of the prediction from states": round(100 * float(np.abs(p - m).mean()), 2), "mean absolute predicted change": round(100 * float(np.abs(p).mean()), 2), "correlation": round(float(np.corrcoef(p, m)[0, 1]), 3) if p.std() and m.std() else None}
                print("  ", score, "| repetitions" if rep else "| versions", k, x)
    json.dump(R, open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
