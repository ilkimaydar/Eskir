"""Everything that the manuscript prints about our own designs, from the unpacked output folders of the runs, without rounding in between (a value that is rounded twice can print a wrong last digit). The rules are those of the design step: his eval_cpu.py and numbers_main.py are run as they are, only their function round keeps eight digits. Then, for the writer: the table of the supplement,
the gain of every design at the 21 shares of past questions, and the error that chance alone would give (whole cases or persons drawn again, 10,000 times; not foreseen in the plan, described as such).
Usage: python3 -B final_own.py <new folder> <new main_numbers.json or -> real|standin <out folder of a run> [...]
Writes into the new folder: eval.json; table_own.csv (long form) and table_wide.csv (one row per design, for the article); gains_own.csv; chance_own.json; extra.json (questions drawn and read, how often the
model calls a note replaced, how it reads the questions, seconds of a test, answers at the token limit, the ten histories with exchanged dates)."""
import builtins
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import eval_cpu as E                                                       # noqa: E402
import numbers_more as M                                                   # noqa: E402

N = M.N
SETS = {"real": "Real histories", "validmem": "ValidMem", "memora": "Memora"}
NAMES = {"P": "show all", "A": "close at once", "E": "close listed kinds", "B": "mark and route", "F": "mark listed kinds and route", "M": "mark and route, told", "C": "test when asked", "D": "test and route", "N": "test when asked, told", "L1": "by labels"}


def runs(folders):
    RUN = {}
    for f in folders:
        s, m, T, used, _ = E.load(f)
        if (s, m) in RUN:
            RUN[s, m][0].update(T); RUN[s, m][1]["own"] = E.pooled(RUN[s, m][1]["own"], used["own"])
        else:
            RUN[s, m] = [T, used]
    return RUN


def chance(RUN):
    """mean over the cells of H2 of |mean of a new draw of the questions - measured mean|: the error of a model that is exactly right"""
    rng, out = np.random.default_rng(20261224), {}
    for which in ("other sets", "own"):
        by = collections.defaultdict(list)
        for (s, m), (T, used) in RUN.items():
            for k in E.KINDS:
                v = [t for t in T.values() if t["kind"] == k and not (which == "own" and t["cal"])]
                if not v:
                    continue
                cl = sorted({t["cluster"] for t in v}); at = {c: i for i, c in enumerate(cl)}; w = rng.integers(0, len(cl), (10000, len(cl)))
                n = np.zeros(len(cl)); np.add.at(n, [at[t["cluster"]] for t in v], 1)
                for d in E.plans(T)[1:]:
                    g = np.zeros(len(cl)); np.add.at(g, [at[t["cluster"]] for t in v], [t["right"][d] - t["right"]["P"] for t in v])
                    b = g[w].sum(1) / n[w].sum(1); x = E.cell(T, [q for q in T if not (which == "own" and T[q]["cal"])], d, k, used[which])
                    by[f"{s}, {m}"].append((100 * float(np.abs(b - g.sum() / n.sum()).mean()), abs(x["error"]), abs(x["measured"]), len(v)))
        every = [y for v in by.values() for y in v]; mean = lambda v: dict(zip(("chance", "account", "nothing changes"), (float(np.mean([y[i] for y in v])) for i in range(3))), cells=len(v))      # noqa: E731
        out[which] = {"all": mean(every), **{r: mean(v) for r, v in by.items()}}
    return out


DRAWN = {"real": (200, 100, 0), "validmem": (193, 150, 42), "memora": (150, 150, 60)}          # PLAN_MEM24.md and PLAN_SEALED.md with amendment 2, which keeps the draw


def extra(folders, RUN):
    """counts that stand in the text; everything from the saved scores and answers of the runs"""
    kinds, X = ("now", "past", "other"), {"read": {}, "drawn": {}, "pairs": {}, "router": {}, "seconds": {}, "at the token limit": 0, "answers": 0, "minutes": {}}
    for (s, m), (T, _) in RUN.items():
        c = collections.Counter(t["kind"] for t in T.values()); X["read"][N.short(s)] = {k: c[k] for k in kinds}; X["drawn"][N.short(s)] = dict(zip(kinds, DRAWN[N.short(s)]))
    X["read in all"], X["drawn in all"] = (sum(v for d in X[k].values() for v in d.values()) for k in ("read", "drawn"))
    add = lambda place, w, yes, n: X["pairs"].setdefault(place, {}).setdefault(w, [0, 0]).__setitem__(slice(None), [X["pairs"][place][w][0] + yes, X["pairs"][place][w][1] + n])      # noqa: E731
    for f in folders:
        r = json.load(open(f + "/result.json", encoding="utf-8")); a = json.load(open(f + "/answers.json", encoding="utf-8")); s = N.short(r.get("set", "real histories"))
        X["at the token limit"] += r["lm"]["cut"]; X["minutes"][os.path.basename(os.path.dirname(os.path.normpath(f)))] = r["lm"]["minutes"]; rt = X["router"].setdefault(s, {k: [0, 0] for k in kinds})
        if s == "real":
            half = set(r["stamp"]["questions"]); v = [("|".join(k.split("|")[:4]), k.split("|")[4], x) for k, x in a.items()]
            for w in ("arrive", "ask"):
                z = [x for q, t, x in v if t == w and q in half]; add(s, w, sum(x > 0 for x in z), len(z))
            for q, t, x in v:
                if t == "router" and q in half:
                    k = {"present": "now"}.get(q.split("|")[0], q.split("|")[0]); rt[k][0] += x > 0; rt[k][1] += 1
            X["answers"] += sum(t == "read" for _, t, _ in v); X["exchanged dates"] = {k: v[0] if isinstance(v, list) else v for k, v in r["losses on half A"]["twins, dates of the last two facts exchanged"].items()}
            if not os.path.isfile(os.path.join(HERE, "..", "..", "results", "losses", "losses_" + r["lm"]["model"] + ".json")):
                continue                                                  # no final losses for this model
            half_a, used, final = r["losses on half A"], r["stamp"]["losses on dialogues"], json.load(open(os.path.join(HERE, "..", "..", "results", "losses", "losses_" + r["lm"]["model"] + ".json"), encoding="utf-8"))["losses"]
            final = {"b": final["b"]["mean, equal weights"]["value"], "c": final["c"]["LongMemEval, past"]["value"]}
            X["questions behind the own losses of the histories"] = {"now": half_a["b"]["n"], "past": half_a["c"]["n"]}; X["losses used for the histories"], X["final losses"] = used, final
            T = RUN[next(k for k in RUN if N.short(k[0]) == "real")][0]
            share = lambda k, z: max(sum(t["effect"][d] == z for t in T.values() if t["kind"] == k) / sum(t["kind"] == k for t in T.values()) for d in E.plans(T)[1:])      # noqa: E731
            X["largest shift of a cell with the final losses"] = 100 * max(share("now", "f") * abs(used["b"] - final["b"]), share("past", "h") * abs(used["c"] - final["c"]))
        else:
            C = json.load(open(f + "/cases.json", encoding="utf-8"))["cases"]; X["answers"] += len(a)
            for w in ("arrive", "ask"):
                z = [float(p) for x in C.values() for _, y in x["each"][w] for _, p in y]; z = [p for p in z if np.isfinite(p)]; add(s, w, sum(p > 0 for p in z), len(z))
                t = X["seconds"].setdefault(s, {}).setdefault(w, [0, 0.0]); t[0] += r["tests"][w]["comparisons"]; t[1] += r["tests"][w]["seconds"]
            for x in C.values():
                rt[x["kind"]][0] += x["router"] > 0; rt[x["kind"]][1] += 1
    for (s, m), (T, _) in RUN.items():
        if N.short(s) == "validmem":
            v = [t["right"]["P"] - t["right"]["L2"] for t in T.values() if t["kind"] == "past" and not t["cal"]]; X["loss c on the other past questions of ValidMem"] = float(np.mean(v)); X["their number"] = len(v)
    for d in X["seconds"].values():
        for w in list(d):
            d[w + ", seconds per test"] = d[w][1] / d[w][0]
    X["pairs"]["all"] = [sum(v[i] for d in X["pairs"].values() for v in d.values()) for i in (0, 1)]
    X["rule of the counts"] = "pairs and router: [called replaced, or read as a question about the present; asked]; seconds: [tests, seconds]"
    return X


def main():
    dest, main_file, mode, folders = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(dest, exist_ok=True); ev = os.path.join(dest, "eval.json")
    if os.path.exists(ev):
        raise SystemExit("this folder is in use; take a new one")
    for mod in (E, N):
        mod.round = lambda v, n=None: builtins.round(v, 8) if n is not None else builtins.round(v)
    keep = sys.argv; print_ = builtins.print
    sys.argv = ["eval_cpu.py", ev, *folders]; builtins.print = lambda *a, **k: None
    E.main()
    builtins.print = print_
    if main_file != "-":
        if os.path.exists(main_file):
            raise SystemExit("the file of the numbers exists already")
        sys.argv = ["numbers_main.py", ev, main_file, mode, *folders]; N.main()
    tmp = main_file if main_file != "-" else os.path.join(dest, "numbers.json")
    if main_file == "-":
        sys.argv = ["numbers_main.py", ev, tmp, mode, *folders]; N.main()
    sys.argv = keep
    num = json.load(open(tmp, encoding="utf-8"))["numbers"]; RUN = runs(folders); g = lambda k, f="value": num[k].get(f) if k in num else None      # noqa: E731
    rows, lines = [], []
    for (s, m), (T, used) in RUN.items():
        a = f"{N.short(s)}.{N.mod(m)}"; qs = [q for q in T if not T[q]["cal"]]; n = collections.Counter(T[q]["kind"] for q in qs); lam = n["other"] / max(1, n["now"] + n["past"])
        ds = [d for d in NAMES if d in next(iter(T.values()))["right"]]; G = E.gains(T, qs, collections.defaultdict(lambda: 1.0), ds)
        for d in ds:
            if d != "P":
                k = f"main.{a}.{N.DES[d]}"
                rows.append({"set": SETS[N.short(s)], "model": m, "design": NAMES[d], **{p: g(f"{k}.{p}") / 100 for p in ("p1", "p2", "p3", "p4")}, "pred_own": g(k + ".pred"), "pred_other": g(k + ".predother"), "meas": g(k + ".meas"), "lo": g(k + ".meas", "lo"), "hi": g(k + ".meas", "hi"),
                             "n_present": n["now"], "n_past": n["past"], "n_other": n["other"]})
            for p in np.arange(21) / 20:
                lines.append({"set": SETS[N.short(s)], "model": m, "design": NAMES[d], "past_share": builtins.round(float(p), 2), "gain": 100 * ((1 - p) * G[d, "now"] + p * G[d, "past"] + lam * G[d, "other"])})
        for w, label in (("own", "chosen, own losses"), ("other sets", "chosen, other losses")):          # the design that the cost model takes at each share, as in H3
            PL = E.plans(T); pr = {(d, k): (lambda x: x["predicted"] / 100 if x else 0.0)(E.cell(T, qs, d, k, used[w])) for d in PL for k in E.KINDS}
            for p in np.arange(21) / 20:
                mix = lambda H, d: (1 - p) * H[d, "now"] + p * H[d, "past"] + lam * H.get((d, "other"), 0.0)      # noqa: B023,E731
                best = max(PL, key=lambda d: (mix(pr, d), -PL.index(d)))
                lines.append({"set": SETS[N.short(s)], "model": m, "design": label, "past_share": builtins.round(float(p), 2), "gain": 100 * mix(G, best), "takes": NAMES[best]})
    wide, short_ = [], {"Real histories": "real", "ValidMem": "vm", "Memora": "me"}
    for d in [d for d in NAMES.values() if d != "show all"]:
        w = {"design": d}
        for r in [r for r in rows if r["design"] == d]:
            w.update({f"{short_[r['set']]}_{c}": r[c] for c in ("pred_own", "pred_other", "meas", "lo", "hi")})
        wide.append(w)
    cols = ["design", *(f"{x}_{c}" for x in short_.values() for c in ("pred_own", "pred_other", "meas", "lo", "hi"))]
    wide = [{c: w.get(c, "not run") for c in cols} for w in wide]
    with open(os.path.join(dest, "extra.json"), "x", encoding="utf-8") as f:
        json.dump(extra(folders, RUN), f, indent=1)
    for name, data in (("table_own.csv", rows), ("table_wide.csv", wide), ("gains_own.csv", lines)):
        with open(os.path.join(dest, name), "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, sorted({k for r in data for k in r}, key=lambda k: [*data[0], "takes"].index(k))); w.writeheader(); w.writerows(data)
    c = chance(RUN); json.dump(c, open(os.path.join(dest, "chance_own.json"), "x"), indent=1)
    # the regret of H3 again from the lines, as a check of the two ways
    for w, key in (("chosen, own losses", "chosen"), ("chosen, other losses", "chosenother"), ("show all", "show")):
        by = []
        for (s, m) in RUN:
            L = [x for x in lines if x["set"] == SETS[N.short(s)] and x["model"] == m]; PL = [NAMES[d] for d in E.plans(RUN[s, m][0])]
            best = {p: max(x["gain"] for x in L if x["past_share"] == p and x["design"] in PL) for p in {x["past_share"] for x in L}}
            by.append(np.mean([best[x["past_share"]] - x["gain"] for x in L if x["design"] == w]))
        assert abs(np.mean(by) - g(f"h3.{key}.all")) < 1e-5, (w, np.mean(by), g(f"h3.{key}.all"))
    print("regret from the lines equals H3; chance:", json.dumps(c["other sets"]["all"]), json.dumps(c["own"]["all"]))


if __name__ == "__main__":
    main()
