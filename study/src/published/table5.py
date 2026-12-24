"""Table 5 of the manuscript (published rules) in the names and the order of the text, from result files only: rates with intervals from MEM-18
(eval_mem18.py --out), and, if they exist, predicted and measured changes from MEM-19 or MEM-19c (account_mem11.py --out, file T5_account.csv).
Usage: python3 -B table5.py <folder with T5_rates.csv> <out.csv> [reader=<folder with T5_account.csv> ...]"""
import csv
import os
import sys

ROWS = [("all notes, dated", "shown", "raw notes", "hybrid"), ("similarity search", "shown", "raw notes", "dense"), ("BM25", "shown", "raw notes", "bm25"), ("LangChain, time-weighted", "ranked lower", "raw notes", "recency_langchain"),
        ("Generative Agents", "ranked lower", "raw notes", "recency_genagents"), ("MemoryBank", "forgotten by age", "raw notes", "forget_memorybank"), ("newest first", "ranked lower", "raw notes", "newest_first"), ("ConvMemory", "tested when asked", "raw notes", "validity_convmemory"),
        ("all facts, dated", "shown", "published facts", "hybrid@fact"), ("Mem0, 2026", "shown", "published facts", "mem0_2026"), ("Mem0, 2025", "overwritten", "published facts", "overwrite_mem0"), ("Graphiti", "shown with its end", "published facts", "invalidate_graphiti"),
        ("Graphiti, date filter", "hidden", "published facts", "graphiti, dates"), ("MemStrata", "closed", "published facts", "keyed_supersession"), ("post-graph-rag", "closed if on the list", "published facts", "listed_graphrag"),
        ("Fortunate Recall", "closed by category", "published facts", "typed_fortunate"), ("Fortunate Recall, its authors' stores", "closed by category", "published facts", "Fortunate Recall, its own decisions")]


def main():
    R = {(r["group"], r["rule"]): r for r in csv.DictReader(open(os.path.join(sys.argv[1], "T5_rates.csv"), encoding="utf-8"))}
    acc = {}
    for a in sys.argv[3:]:
        reader, folder = a.split("=", 1)
        for r in csv.DictReader(open(os.path.join(folder, "T5_account.csv"), encoding="utf-8")):
            acc.setdefault(reader, {})[r["system"].rsplit(" [", 1)[0], r["questions"]] = r
    out = []
    for name, old, group, rule in ROWS:
        r = R.get((group, rule))
        if r is None:
            continue
        x = {"rule": name, "old note is": old, "reads": "user notes" if group == "raw notes" else "facts by GPT-4.1-mini", "row of the harness": rule}
        for p, say in (("p1", "present: outdated gone, current kept"), ("p2", "present: current gone"), ("p3", "past: needed gone"), ("p4", "other: needed gone")):
            if r.get(p):
                x.update({say: round(100 * float(r[p]), 1), say + ", low": round(100 * float(r[p + " low"]), 1), say + ", high": round(100 * float(r[p + " high"]), 1), say + ", n": r[p + " n"]})
        for reader, d in acc.items():
            for k, say in (("now", "present"), ("past", "past"), ("other", "other")):
                c = d.get((rule, k))
                if c:
                    x.update({f"{reader}, {say}: predicted": c["predicted"], f"{reader}, {say}: measured": c["measured"], f"{reader}, {say}: low": c["low"], f"{reader}, {say}: high": c["high"]})
        out.append(x)
    keys = list(dict.fromkeys(k for x in out for k in x))
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(out)
    print(sys.argv[2], len(out), "rows,", len(keys), "columns; missing:", [n for n, _, g, r in ROWS if (g, r) not in R])


if __name__ == "__main__":
    main()
