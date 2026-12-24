"""Numbers of RQ5 and RQ6 for the text, from the unpacked output folders of the runs, by the functions of eval_cpu.py. Runs no model.
Usage: python3 -B numbers_main.py EVAL.json OUT.json real|standin FOLDER [FOLDER ...]     EVAL.json is the report of eval_cpu.py on the same folders
Keys (points or percent; an interval stands in lo, hi):
  main.<set>.<model>.<design>.pred        gain over showing all notes per question about a changed pair at 17/78 = 21.8 percent of past questions, predicted with the losses of the set's own calibration questions
  main.<set>.<model>.<design>.predother   the same, losses from other sets;   .meas  measured, 95 percent interval over cases or persons (2,000 resamples);   .p1 .p2 .p3 .p4  the four rates, percent
  main.<set>.<model>.all.<kind>           accuracy with all notes, percent;   main.<set>.<model>.n.<kind>  number of questions behind the measured columns
  loss.<set>.<model>.<b|c1|c|c0>          losses of the calibration questions, points
  h2.<own|other>.<error|nothing|ratio|losses|covariance|otherchanges|holds>     h3.<choice or design>.<all|low>  mean regret over 21 mixes, over the 7 up to 30 percent     h4.<set>.<model>.<waiting|seeing|waitingtold|seeingtold>     h5.<design>.<model>.<from>.<to>.<loss|allowed|n>
set: real, validmem, memora, lme; model: q17, q4b; design: close, closesafe and marksafe (real histories only), mark, ask, askroute, marktold and asktold (the memory is told whether the question looks back), labels; kind: now (present), past, other
A file made with standin has "real": false and 99.9 wherever a run is missing: for testing the build only, never for print."""
import collections, datetime, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_cpu as E

DES = {"A": "close", "E": "closesafe", "B": "mark", "F": "marksafe", "C": "ask", "D": "askroute", "L1": "labels", "M": "marktold", "N": "asktold"}
CH = {"chosen, own losses": "chosen", "chosen, losses from other sets": "chosenother", "P": "show", **{k: v for k, v in DES.items() if k not in ("L1", "M", "N")}}
short = lambda s: next(v for k, v in (("real", "real"), ("valid", "validmem"), ("memora", "memora"), ("longmem", "lme")) if s.lower().startswith(k))      # noqa: E731
mod = lambda m: {"qwen3-1.7b": "q17", "qwen3-4b": "q4b"}[m]      # noqa: E731
rng = np.random.default_rng(20261224)


def main():
    ev, out, mode, folders = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2], sys.argv[3], sys.argv[4:]
    assert mode in ("real", "standin")
    RUN, N, src = {}, {}, {}
    for f in folders:
        s, m, T, used, _ = E.load(f); src[f] = hashlib.sha256(open(f + "/result.json", "rb").read()).hexdigest()
        if (s, m) in RUN:
            RUN[s, m][0].update(T); RUN[s, m][1]["own"] = E.pooled(RUN[s, m][1]["own"], used["own"])
        else:
            RUN[s, m] = [T, used]
    def put(k, v, lo=None, hi=None): N[k] = {"value": round(float(v), 2), **({"lo": round(float(lo), 2), "hi": round(float(hi), 2)} if lo is not None else {})}
    pi = E.MIX; put("main.past_share", 100 * pi)
    for (s, m), (T, used) in RUN.items():
        a = f"{short(s)}.{mod(m)}"; qs = [q for q in T if not T[q]["cal"]]; cl = sorted({T[q]["cluster"] for q in qs}); n = collections.Counter(T[q]["kind"] for q in qs)
        lam = n["other"] / max(1, n["now"] + n["past"]); mix = lambda g, d: 100 * ((1 - pi) * g[d, "now"] + pi * g[d, "past"] + lam * g[d, "other"])      # noqa: E731
        for k in E.KINDS:
            if n[k]: put(f"main.{a}.all.{k}", 100 * E.P_right([T[q] for q in qs if T[q]["kind"] == k])); put(f"main.{a}.n.{k}", n[k])
        for x in ("b", "c1", "c", "c0"): put(f"loss.{a}.{x}", 100 * used["own"][x])
        ds = [d for d in DES if d in next(iter(T.values()))["right"]]; G = E.gains(T, qs, collections.defaultdict(lambda: 1.0), ds)
        B = [E.gains(T, qs, dict(zip(cl, rng.multinomial(len(cl), [1 / len(cl)] * len(cl)))), ds) for _ in range(2000)]
        for d, name in ((d, DES[d]) for d in ds):
            put(f"main.{a}.{name}.meas", mix(G, d), *np.quantile([mix(g, d) for g in B], [.025, .975]))
            for w, key in (("own", "pred"), ("other sets", "predother")):
                pr = {(d, k): (lambda x: x["predicted"] / 100 if x else 0.0)(E.cell(T, qs, d, k, used[w])) for k in E.KINDS}; put(f"main.{a}.{name}.{key}", mix(pr, d))
            e = {k: [T[q]["effect"][d] for q in qs if T[q]["kind"] == k] for k in E.KINDS}; share = lambda k, z: 100 * e[k].count(z) / len(e[k]) if e[k] else 0.0      # noqa: E731
            for p, k, z in (("p1", "now", "f"), ("p2", "now", "h"), ("p3", "past", "h"), ("p4", "other", "h")): put(f"main.{a}.{name}.{p}", share(k, z))
        for x, y in (("waiting", "waiting: B minus the better of A and showing all"), ("seeing", "seeing: D minus B"), ("waitingtold", "waiting, told whether the question looks back: M minus the better of A and showing all"), ("seeingtold", "seeing, told: N minus M")): put(f"h4.{a}.{x}", *ev["H4, at 22 percent of past questions, points"][f"{s}, {m}"][y])
    for w, key in (("own", "own"), ("other sets", "other")):
        h = ev[f"H2, losses: {w}"]; put(f"h2.{key}.error", h["mean absolute error, points"]); put(f"h2.{key}.nothing", h["of 'nothing changes'"]); N[f"h2.{key}.ratio"] = {"value": h["ratio"]}; N[f"h2.{key}.holds"] = {"value": bool(h["holds (at most one half)"])}
        for x, y in (("losses", "losses"), ("covariance", "covariance"), ("other changes", "otherchanges")): put(f"h2.{key}.{y}", h["mean absolute part"][x])
    reg = list(ev["H3, by run"].values())
    for n_, key in CH.items():
        if not all(n_ in r for r in reg): continue                          # a design that not every run has gets no mean
        put(f"h3.{key}.all", np.mean([r[n_][0] for r in reg])); put(f"h3.{key}.low", np.mean([r["mixes up to 30 percent past questions"][n_][0] for r in reg]))
    for name, h in ev["H5"].items():                                       # "B, model: cut of X used on Y"
        d, rest = name.split(", ", 1); m, rest = rest.split(": cut of "); x, y = rest.split(" used on "); k = f"h5.{DES[d]}.{mod(m)}.{short(x)}.{short(y)}"
        put(k + ".loss", 100 * h["lose a needed note"]); put(k + ".allowed", 100 * h["allowed"]); put(k + ".n", h["questions"])
    if mode == "standin":
        for s in ("real", "validmem", "memora"):
            for m in ("q17", "q4b"):
                for k in [k for k in N if k.split(".")[0] in ("main", "loss", "h4") and len(k.split(".")) > 3]: N.setdefault(".".join([k.split(".")[0], s, m, *k.split(".")[3:]]), {"value": 99.9, "lo": 99.9, "hi": 99.9})
        for d in ("mark", "askroute"):
            for m in ("q17", "q4b"):
                for x, y in (("validmem", "memora"), ("memora", "validmem")):
                    for z in ("loss", "allowed", "n"): N.setdefault(f"h5.{d}.{m}.{x}.{y}.{z}", {"value": 99.9})
    json.dump({"real": mode == "real", "made": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "how": __doc__, "eval_report_sha256": hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(), "eval_program_sha256": hashlib.sha256(open(E.__file__, "rb").read()).hexdigest(), "sources": src, "numbers": dict(sorted(N.items()))}, open(out, "x", encoding="utf-8"), indent=1)
    print(len(N), "numbers", "for print" if mode == "real" else "STAND-IN", out)


if __name__ == "__main__":
    main()
