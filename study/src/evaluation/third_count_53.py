"""Third count of MEM-53, own lines, nothing imported from the runs or from the first two counts.
Reads the lists built again (results/reading/MEM-53) and the stored answers of MEM-51 (cases.json, routers.json, printed.json). Prints, for Memora: how many left-out questions about the
present get their needed note once the outdated notes are hidden or with twelve places, which of them is a near tie (its note holds the last of the ten places of the new list with
nothing hidden, although the runs left the question out), and the change against showing all notes on all drawn questions with and without this one. Usage, in the folder above src: python3 -B src/evaluation/third_count_53.py; what it printed stands in results/reading/MEM-53/third_count.txt"""
import collections
import json

import numpy as np

R = "results/reading/"
M = R + "MEM-51/"
PI = 17 / 78


def take(order, x, n):                                      # ten (or n) notes in the order of their rank, 1,500 tokens, equal lines once
    out, used, seen = [], 0, set()
    for i in order:
        if len(out) == n:
            break
        if x["line"][i] in seen or used + x["tokens"][i] > 1500:
            continue
        out.append(i)
        used += x["tokens"][i]
        seen.add(x["line"][i])
    return out


def has(x, shown):
    lines = {x["line"][i] for i in shown}
    return bool(x["needed"]) and all(g and any(x["line"][i] in lines for i in g) for g in x["needed"])


lists = json.load(open(R + "MEM-53/room_memora.json", encoding="utf-8"))
read = set(json.load(open(M + "qwen3-8b_memora/cases.json", encoding="utf-8"))["cases"])
left = []
for x in lists:
    if x["qid"] in read:
        continue
    n = len(x["rows"])
    old = {i for g in x["outdated"] for i in g} - {i for g in x["needed"] for i in g}
    ten = take(range(n), x, 10)
    stay = [i for i in ten if i not in old]
    hidden = take(stay + [i for i in range(n) if i not in old and i not in stay], x, 10)
    left.append({"q": x["qid"], "unit": x["cluster"], "kind": x["kind"], "enters": not has(x, ten) and has(x, hidden), "twelve": not has(x, ten) and has(x, take(range(n), x, 12)),
                 "tie": x["kind"] == "now" and has(x, ten) and bool(old & set(ten)), "beside": x["kind"] == "now" and has(x, ten) and not old & set(ten)})
now = [r for r in left if r["kind"] == "now"]
print("left out", len(left), "| about the present", len(now), "| needed note in view, nothing outdated beside it", sum(r["beside"] for r in now), "| enters by hiding", sum(r["enters"] for r in now),
      "| with twelve places", sum(r["twelve"] for r in now), "| the same questions", [r["q"] for r in now if r["enters"]] == [r["q"] for r in now if r["twelve"]], "| near tie", [r["q"] for r in now if r["tie"]])
for m in ("qwen3-8b", "phi-4"):
    C = json.load(open(M + m + "_memora/cases.json", encoding="utf-8"))["cases"]
    rule, printed = (json.load(open(M + f"{m}_memora/{f}.json", encoding="utf-8")) for f in ("routers", "printed"))
    share = np.mean([int(c["right"][6]) for c in C.values() if c["kind"] == "now"])
    for design in ("marks with the date rule", "by labels", "close at once", "marks printed"):
        for name, tie in (("eight", 1), ("seven, without the near tie", 0)):
            S = collections.defaultdict(lambda: [0.0, 0])
            for q, c in C.items():
                if not c["calibration"]:
                    r = c["right"]                          # places: show all, close, mark and route, asked, asked and route, labels closed, labels for the present only
                    v = {"marks with the date rule": r[0] if rule[q]["date rule"] else r[1], "by labels": r[6], "close at once": r[1], "marks printed": printed[q]["right"]}[design]
                    S[c["cluster"], c["kind"]][0] += float(v) - int(r[0])
                    S[c["cluster"], c["kind"]][1] += 1
            for r in left:
                S[r["unit"], r["kind"]][0] += share * (r["enters"] or (r["tie"] and tie)) * (r["kind"] == "now" and design != "marks printed")
                S[r["unit"], r["kind"]][1] += 1
            P = sorted({u for u, _ in S})
            A = np.array([[S[u, k] for k in ("now", "past", "other")] for u in P], float)
            lam = A[:, 2, 1].sum() / A[:, :2, 1].sum()
            W = np.vstack([np.ones(len(P)), np.random.default_rng(7).multinomial(len(P), [1 / len(P)] * len(P), size=20000)])
            T = np.tensordot(W, A, axes=(1, 0))
            V = 100 * (T[:, :, 0] / np.maximum(T[:, :, 1], 1e-9)) @ np.array([1 - PI, PI, lam])
            print(m, "|", design, "|", name, "|", round(V[0], 2), np.round(np.quantile(V[1:], [.025, .975]), 2), "|", int(A[:, :, 1].sum()), "questions,", len(P), "persons")
