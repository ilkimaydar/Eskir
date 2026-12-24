"""One table of the losses b (a replaced value stands beside the current one) and c, c1, c0 (the needed note is missing) of reading models, from answers that others
published and from our own small runs, for figure F7. Reads result files only; a value whose per-question answers are not public is marked "counts only".
Usage: python3 -B published_losses.py <folder with 19_final_controlled_qwen25.jsonl and 20b_final_controlled_qwen3.jsonl> <out.csv> [<reader>=<json printed by losses_sealed.py> ...]"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(20261224)
rd = lambda p: json.load(open(os.path.join(HERE, "..", "..", "results", "published", p), encoding="utf-8"))      # noqa: E731
ROWS = []


def add(model, data, text, dates, loss, v, lo, hi, n, how, source):
    ROWS.append({"model": model, "data": data, "list": text, "dates printed": dates, "loss": loss, "value": round(v, 4), "low": None if lo is None else round(lo, 4), "high": None if hi is None else round(hi, 4), "questions": n, "evidence": how, "source": source})


def exact(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def main():
    folder, out, *own = sys.argv[1:]
    B = rd("published_bc.json"); S = "gpt-4o-2024-08-06"; src = "2612.15556, github.com/mnemoverse/merge-accountability 7f575c1799"
    for k, loss, text in (("b, their 61 current-value questions, their verdict", "b", "their verdict"), ("b, our changed questions, value match", "b", "value match"), ("c, their look-back questions with an answer, their verdict", "c", "their verdict")):
        x = B[k]; add(S, "LongMemEval, update questions", f"two whole sessions, newer one first; {text}", "yes", loss, x["value"], *x["ci"], x["n"], "same questions, both lists", src)
    P = rd("published_states.json")["losses"]
    for m in ("gpt-4o-mini", "gpt-4o"):
        for k, x in P[m + ", value match"].items():
            loss = k.split(":")[0]
            if loss in ("b", "c1", "c0") and "across questions" in x:
                add(m, "LongMemEval", "published lists of short facts, 2 to 7 lines; value match", "yes", loss, x["across questions"][0], *x["across questions"][1], min(x["questions"]), "published lists, across questions", "Fortunate Recall, archive zenodo.org/records/20067778")
    add("Gemini 3.6 Flash", "LongMemEval, update questions", "graph memory, replaced passages hidden or not; three judges", "not checked", "b", 0.0, None, None, 58, "counts only (56 of 58 right both ways, so at most 2 can have been misled)", "2612.14093, Table 4")
    add("Gemini 3.6 Flash", "LongMemEval, history or comparison", "the same", "not checked", "c", 10 / 14, *exact(10, 14), 14, "counts only (14 against 4 right)", "2612.14093, Table 4")
    for f, m in (("19_final_controlled_qwen25.jsonl", "Qwen2.5-7B"), ("20b_final_controlled_qwen3.jsonl", "Qwen3-14B")):
        r = {}
        for x in map(json.loads, open(os.path.join(folder, f), encoding="utf-8")):
            r.setdefault(x["question_index"], {})[x["condition"]] = float(x["substring_exact_match"])
        d = np.array([v["latest_plus_3_unrelated"] - v["old_plus_latest_plus_2_unrelated"] for v in r.values()]); b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        add(m, "FactConsolidation 6K", "four one-line statements with order numbers", "no, order numbers", "b", float(d.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(d), "same questions, both lists", "2610.36308, github.com/oleeviyababu/Memory_Conflict")
    A = rd("PUB2/published_account.json")
    for part, dates in (("made lists, no dates", "no"), ("made lists, dates printed", "year")):
        for m, x in A[part]["by reader"].items():
            for k, loss, o in (("b", "b", "both orders"), ("b, current first", "b", "current first"), ("b, outdated first", "b", "outdated first"), ("c1", "c1", "both orders")):
                add({"glm-4.6": "GLM-4.6", "qwen2.5:14b": "Qwen2.5-14B"}[m], "StaleBench, 468 changed facts", f"one or two one-line facts, {o}", dates, loss, x[k]["value"], *x[k]["ci"], x[k]["n"], "same questions, both lists", "2611.19752, github.com/thenexuslab/stalebench-release 724fccc1ec4c")
    src, text = "MemFSM, EMNLP 2026 main 260, github.com/zhoushuo119-creator/MemFSM 4bf195721890", "2 to 5 short notes and 10 of other cases, without and with their marks; three judges"
    for x in csv.DictReader(open(os.path.join(HERE, "..", "..", "results", "published", "PUB3", "losses_validmem.csv"), encoding="utf-8")):           # ten models on ValidMem; "clean" is the list of their system, which hides notes past their end as well
        if x["protocol"] == "10 more notes, three judges" and x["cases"] == "kept by our rule" and x["scored by"] == "theirs" and x["term"] == "b":
            add(x["model"], "ValidMem", text, "no", "b", *(float(x[k]) for k in ("value", "low", "high")), int(x["n"]), "same questions, both lists", src)
    M = rd("PUB3/more.json")
    for m, x in M["c', the old value holds again and its note is hidden"].items():                                 # c': the older fact holds again, so this is not a question about the past in the strict sense
        add(m, "ValidMem, old value holds again", text, "no", "c'", x["value"], x["low"], x["high"], x["n"], "same questions, both lists", src)
    x = M["c, their 50 questions about the replaced value, GPT-4o mini"]["older note hidden by D"]
    add("GPT-4o mini", "ValidMem, asked for the replaced value", text, "no", "c", x["value"], x["low"], x["high"], x["n"], "same questions, both lists", src)
    for a in own:
        m, f = a.split("=", 1); J = json.load(open(f, encoding="utf-8"))["losses"]
        for loss, by in J.items():
            for s, x in by.items():
                if not isinstance(x, dict):                                  # notes beside the values: questions that were left out
                    continue
                add({"qwen3-1.7b": "Qwen3-1.7B (ours)", "qwen3-4b": "Qwen3-4B (ours)"}[m], s, "six notes, user turns; value match", "yes", loss, x["value"], *x["interval"], x.get("n", ""), "same questions, both lists", "MEM-01r1, MEM-01s, MEM-01t")
    with open(out, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, list(ROWS[0])); w.writeheader(); w.writerows(ROWS)
    for r in ROWS:
        print("%-20s %-36s %-20s %-3s %7.3f [%s, %s] n=%s | %s" % (r["model"], r["data"][:36], r["dates printed"], r["loss"], r["value"], r["low"], r["high"], r["questions"], r["list"][:70]))


if __name__ == "__main__":
    main()
