"""Does it help to choose by the model? Losses from one half of the questions, choice of the design, score on the other half (no model runs here).
Answers to the same question in two lists: with the outdated note beside the current one and without it (present questions), with the older note and
without it (past questions). Readers: gpt-4o (published answers, Mnemoverse, github.com/mnemoverse/merge-accountability 7f575c1799, newer session
first, verdicts of the authors), Qwen3-1.7B and Qwen3-4B (controlled lists of MEM-01r1 and MEM-01s, value match, newest last).
Two designs that cannot see the question: show everything, or close at once (errors of the marks left out). For a share pi of past questions the
model closes if pi < b/(b + c). Compared on the other half with always showing, always closing, and the better of the two (regret 0). Beside it "routing": old notes are hidden only
when the question is read as one about the present; r1 of the present questions are read as past, r2 of the past ones as present. A router sees more than
the two designs, so its regret can be negative: that is its gain over the better one of them. Version of 2026-12-24T06:50Z: 10,000 halves, routing, value match.
Usage: python3 -B choice_halves.py <folder degenerate-baseline> <longmemeval_oracle.json> <out.json> [executed MEM-01r1 or MEM-01s notebooks ...]"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "published_rules")]

PI = np.linspace(0, 1, 21)


ROUTERS = ((0.0, 0.0), (0.1, 0.1), (0.2, 0.2))                          # assumed errors; measured ones come with MEM-27r


def study(present, past, seed=20261224, splits=10000, routers=ROUTERS):
    """present: (right with both, right with the current note alone); past: (right with both, right with the newer note alone)."""
    U, V = np.array(present, float), np.array(past, float)
    rng = np.random.default_rng(seed)
    out = {k: np.zeros((splits, len(PI))) for k in ("chosen by the model", "always show", "always close", *(f"routing, errors {a:g} and {b:g}" for a, b in routers))}
    for s in range(splits):
        u, v = rng.permutation(len(U)), rng.permutation(len(V))
        for one, two in ((0, 1), (1, 0)):                                # both halves serve once for the losses and once for the score
            U1, U2, V1, V2 = (x[p[h::2]] for x, p, h in ((U, u, one), (U, u, two), (V, v, one), (V, v, two)))
            b, c = max(float((U1[:, 1] - U1[:, 0]).mean()), 0.0), max(float((V1[:, 0] - V1[:, 1]).mean()), 0.0)
            show = (1 - PI) * U2[:, 0].mean() + PI * V2[:, 0].mean()
            close = (1 - PI) * U2[:, 1].mean() + PI * V2[:, 1].mean()
            best = np.maximum(show, close)
            take = PI < b / (b + c) if b + c > 0 else np.zeros(len(PI), bool)
            for k, a in (("chosen by the model", np.where(take, close, show)), ("always show", show), ("always close", close)):
                out[k][s] += (best - a) / 2
            for r1, r2 in routers:
                a = (1 - PI) * ((1 - r1) * U2[:, 1].mean() + r1 * U2[:, 0].mean()) + PI * ((1 - r2) * V2[:, 0].mean() + r2 * V2[:, 1].mean())
                out[f"routing, errors {r1:g} and {r2:g}"][s] += (best - a) / 2
    b, c = float((U[:, 1] - U[:, 0]).mean()), float((V[:, 0] - V[:, 1]).mean())
    low = PI <= 0.31
    say = lambda x: [round(100 * float(x.mean()), 2), [round(100 * float(np.quantile(x.mean(1), q)), 2) for q in (0.025, 0.975)]]      # noqa: E731
    return {"questions": {"present": len(U), "past": len(V)}, "b": round(b, 4), "c": round(c, 4), "threshold": round(max(b, 0) / max(max(b, 0) + max(c, 0), 1e-9), 4),
            "mean regret over all shares of past questions, points": {k: say(v) for k, v in out.items()}, "shares up to 0.3 only": {k: say(v[:, low]) for k, v in out.items()},
            "largest regret of the choice at one share": round(100 * float(out["chosen by the model"].mean(0).max()), 2)}


def main():
    folder, oracle, fout, *own = sys.argv[1:]
    A = {c: {r["question_id"]: r for r in map(json.loads, open(os.path.join(folder, f"answers_{c}.jsonl"), encoding="utf-8"))} for c in ("invalidated", "store_both")}
    their = {r["question_id"]: r["class"] for r in csv.DictReader(open(os.path.join(folder, "question_classes.csv"), encoding="utf-8"))}
    ok = lambda i: (bool(A["store_both"][i]["correct"]), bool(A["invalidated"][i]["correct"]))                                           # noqa: E731
    R = {"gpt-4o, published": study([ok(i) for i, k in their.items() if k == "current-value"], [ok(i) for i, k in their.items() if k == "lookback" and not i.endswith("_abs")])}
    from memeval.bench import kind
    from memeval.datasets import longmemeval
    from memeval.scoring import contains
    Q = {q.qid: q for q in longmemeval(oracle)[1]}                               # the same answers by the value match of the study
    hit = lambda i, c: any(contains(A[c][i]["reader_answer"], v) for v in Q[i].gold_aliases)                                      # noqa: E731
    pick = lambda k: [(hit(i, "store_both"), hit(i, "invalidated")) for i in their if kind(Q[i]) == k and Q[i].gold_aliases]      # noqa: E731
    R["gpt-4o, published, value match"] = study(pick("changed"), pick("earlier"))
    if own:
        from stamp_predictions import unpacked
        got = {}
        for p in own:
            for r, a in unpacked(p)["answers"].items():
                got.setdefault(r, {}).update(a)
        for r, a in got.items():
            def pairs(source, one, two):
                ids = sorted({k.split("|")[1] for k in a if k.split("|")[0] == source})
                return [(a[f"{source}|{i}|{one}|A"][0] == "right", a[f"{source}|{i}|{two}|A"][0] == "right") for i in ids if f"{source}|{i}|{one}|A" in a and f"{source}|{i}|{two}|A" in a]
            past = pairs("LongMemEval, past", "both", "outdated")
            for name, sets in (("LongMemEval", ["LongMemEval"]), ("LongMemEval and BEAM", ["LongMemEval", "BEAM"])):
                R[f"{r}, present questions of {name}"] = study([x for s in sets for x in pairs(s, "both", "needed")], past)
    json.dump(R, open(fout, "w", encoding="utf-8"), indent=1)
    for k, v in R.items():
        print(k, json.dumps({a: b for a, b in v.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
