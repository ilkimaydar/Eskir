"""Table 3: kinds of the changed pairs in the opened sets, from the label files. Usage: python3 make_table3.py (writes tables/table3_kinds.csv, prints the summary)."""
import collections, csv, json, os
H = os.path.dirname(os.path.abspath(__file__)); K = json.load(open(H + "/kinds.json"))["kinds"]; NAME = {k["letter"]: k["name"] for k in K}; SEVERAL = {k["letter"] for k in K if k["several"] == "yes"}
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t", quoting=3))
def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n; A, B = collections.Counter(a), collections.Counter(b); pe = sum(A[k] * B[k] for k in A) / n ** 2; return po, (po - pe) / (1 - pe) if pe < 1 else 1.0
S = {}
for name, f in (("LongMemEval", "lme"), ("BEAM", "beam"), ("RUMBA", "rumba")):
    a, b = rd(f"{H}/labels/{f}_pass1.tsv"), {r["id"]: r for r in rd(f"{H}/labels/{f}_pass2.tsv")}; S[name] = [(r["id"], r["kind"], b[r["id"]]["kind"], r["both"], b[r["id"]]["both"], r["asks"], b[r["id"]].get("asks") or r["asks"]) for r in a]
S["MemBench"] = [(r["id"], r["kind"], r["kind"], "n", "n", "now", "now") for r in rd(f"{H}/labels/membench_by_source.tsv")]
model = f"{H}/second_labeller/out/labels.json"; M = json.load(open(model)) if os.path.exists(model) else {}
rows = []
for s, L in S.items():
    for k in NAME:
        T = [x for x in L if x[1] == k]
        rows.append([s, k, NAME[k], len(T), sum(x[2] == k for x in L), sum(x[3] == "y" for x in T), sum(x[4] == "y" for x in L if x[2] == k), sum(x[5] == "now" for x in T), sum(x[5] == "past" for x in T), sum(x[5] == "both" for x in T), sum(x[5] in ("no answer", "no old value") for x in T), sum(M.get(x[0], {}).get("kind") == k for x in L) if M else "", sum(M.get(x[0], {}).get("both") == "yes" for x in T) if M else "",
                     sum(x[6] == "past" for x in L if x[2] == k), sum(x[6] == "both" for x in L if x[2] == k), sum(x[6] in ("no answer", "no old value") for x in L if x[2] == k)])
head = ["set", "kind", "name", "pairs, first pass", "pairs, second pass", "older value can still hold, first pass", "older value can still hold, second pass", "asks for the present", "asks for the past", "needs both values", "no answer or no old value", "pairs, open model", "older value can still hold, open model", "asks for the past, second pass", "needs both values, second pass", "no answer or no old value, second pass"]
if __name__ == "__main__":
    with open(os.environ.get("OUT", "table3_kinds.csv"), "x", newline="", encoding="utf-8") as f: w = csv.writer(f); w.writerow(head); w.writerows(rows)      # an older table is renamed first, never overwritten
    print(f"{'kind':32s}" + "".join(f"{s:>14s}" for s in S) + "   all  older still holds (pass 1, 2)   past")
    for k in NAME:
        r = [x for x in rows if x[1] == k]; print(f"{k} {NAME[k]:30s}" + "".join(f"{x[3]:14d}" for x in r) + f"{sum(x[3] for x in r):6d} {sum(x[5] for x in r):6d} {sum(x[6] for x in r):6d} {sum(x[8] for x in r):18d}")
    for s, L in S.items():
        if s != "MemBench":
            a, b = kappa([x[1] for x in L], [x[2] for x in L]), kappa([x[3] for x in L], [x[4] for x in L]); print(f"{s}: {len(L)} pairs, two passes: same kind {a[0]:.3f} (kappa {a[1]:.3f}), same 'older can still hold' {b[0]:.3f} (kappa {b[1]:.3f})")
            if M:
                T = [x for x in L if M.get(x[0], {}).get("kind")]; c = kappa([x[1] for x in T], [M[x[0]]["kind"] for x in T]); one = kappa([x[1] in SEVERAL for x in T], [M[x[0]]["kind"] in SEVERAL for x in T]); print(f"   open model against the first pass: {len(T)} pairs, same kind {c[0]:.3f} (kappa {c[1]:.3f}); same side of the line 'several values at once' {one[0]:.3f} (kappa {one[1]:.3f})")
    A = [x for L in S.values() for x in L]; print("all", len(A), "older value can still hold", sum(x[3] == "y" for x in A), sum(x[4] == "y" for x in A), "asks for the past", sum(x[5] == "past" for x in A), sum(x[6] == "past" for x in A), "needs both values", sum(x[5] == "both" for x in A), sum(x[6] == "both" for x in A), "no answer or no old value", sum(x[5] in ("no answer", "no old value") for x in A), sum(x[6] in ("no answer", "no old value") for x in A), "| kinds with several values", sum(x[1] in SEVERAL for x in A), "of these older value can still hold", sum(x[1] in SEVERAL and x[3] == "y" for x in A), sum(x[2] in SEVERAL and x[4] == "y" for x in A))
