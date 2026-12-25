"""MEM-52, evaluation (written and hashed before any answer): right answers in the forms of a list, paired differences with intervals, a reader of the last line on the same lists, rule of decision.
Usage: python3 order_eval.py out.json questions.json answers.json [more answers.json]"""
import json, sys
import numpy as np
import facts_read as X
import order_lists as O

MARGIN, DRAWS = 10.0, 10000


def table(items, ans):
    """one row per question whose three main forms were read"""
    rows = []
    for x in items:
        if not all(f"{x['id']}|{f}" in ans for f in O.MAIN):
            continue
        r = {"id": x["id"], "kind": x["kind"], "subject": x["subject"], "facts": len(x["P"])}
        for f in O.FORMS:
            k = f"{x['id']}|{f}"
            if k not in ans:
                continue
            g = X.grade(x, ans[k])
            last = O.last_value(x, f)
            r[f] = {"right": float(g in ("right", "both")), "right alone": float(g == "right"), "last line valid": float(last in x["valid"]), "says that it does not know": float("don't know" in ans[k].lower()),
                    "names newest": float(X.contains(ans[k], x["P"][-1][1])), "names last line": float(X.contains(ans[k], last)), "newest is last": float(last == x["P"][-1][1]),
                    "names another value": float(g in ("wrong", "both"))}
        rows.append(r)
    return rows


def boot(rows, funcs, seed):
    """funcs: name -> function of a weight vector; draws of subjects; the first value is the estimate"""
    subj = sorted({r["subject"] for r in rows})
    at = np.array([subj.index(r["subject"]) for r in rows])
    rng = np.random.default_rng(seed)
    W = np.vstack([np.ones(len(subj)), rng.multinomial(len(subj), [1 / len(subj)] * len(subj), size=DRAWS)]).astype(float)[:, at]
    out = {}
    for n, f in funcs.items():
        v = f(W)
        lo, hi = np.nanquantile(v[1:], (.025, .975))
        out[n] = {"value": round(float(v[0]), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}
    return out


def evaluate(items, ans, seed=20261225):
    R = table(items, ans)
    out = {"questions": {k: sum(r["kind"] == k for r in R) for k in ("present", "past")}, "margin": MARGIN}
    for kind in ("present", "past"):
        v = [r for r in R if r["kind"] == kind]
        if not v:
            continue
        col = lambda f, c, v=v: np.array([r[f][c] for r in v])          # noqa: E731
        mean = lambda y: (lambda W: 100 * (W @ y) / W.sum(1))           # noqa: E731
        d = {}
        for f in O.MAIN:
            d[f"right, {f}"] = mean(col(f, "right"))
            d[f"right alone, {f}"] = mean(col(f, "right alone"))
            d[f"last line valid, {f}"] = mean(col(f, "last line valid"))
            d[f"does not know, {f}"] = mean(col(f, "says that it does not know"))
        for f in O.MAIN[1:]:
            d[f"loss, {f}"] = mean(col("sorted", "right") - col(f, "right"))
        s = col("sorted", "last line valid") - col("random", "last line valid")
        d["loss of a reader of the last line, random"] = mean(s)
        y = col("sorted", "right") - col("random", "right")
        if kind == "present":
            d["loss, random, as a share of that of a reader of the last line"] = lambda W, y=y, s=s: (W @ y) / np.where(W @ s > 0, W @ s, np.nan)
        u = [r for r in v if not r["random"]["newest is last"]]          # lists in random order whose last line on the subject is not the newest note
        out[kind] = boot(v, d, seed + (kind == "past"))
        if u:
            m = lambda c: mean(np.array([r["random"][c] for r in u]))    # noqa: E731
            out[kind]["random, newest note not in the last line"] = {"questions": len(u), **boot(u, {"names newest": m("names newest"), "names last line": m("names last line"), "right": m("right")}, seed + 5)}
        w = [r for r in v if "newest first" in r]
        if w:
            z = lambda f, c: np.array([r[f][c] for r in w])             # noqa: E731
            out[kind]["newest first"] = {"questions": len(w), **boot(w, {"right": mean(z("newest first", "right")), "loss": mean(z("sorted", "right") - z("newest first", "right"))}, seed + 7)}
        out[kind]["sorted right, other wrong"] = {f: int((col("sorted", "right") > col(f, "right")).sum()) for f in O.MAIN[1:]}
        out[kind]["sorted wrong, other right"] = {f: int((col("sorted", "right") < col(f, "right")).sum()) for f in O.MAIN[1:]}
    if "present" in out:
        p = out["present"]["loss, random"]
        out["decision"] = "A, dates are read" if p["hi"] < MARGIN else "B, the order carries it" if p["lo"] > MARGIN else "C, open"
        q = out["present"]["loss, no dates"]
        out["order alone"] = "suffices" if q["hi"] < MARGIN else "does not suffice" if q["lo"] > MARGIN else "open"
    if "past" in out:
        q = out["past"]["loss, no dates"]
        out["dates in the sorted list, questions about the past"] = "used" if q["lo"] > 0 else "not shown"
    return out, R


if __name__ == "__main__":
    items, ans = json.load(open(sys.argv[2], encoding="utf-8")), {}
    for f in sys.argv[3:]:
        ans.update(json.load(open(f, encoding="utf-8")))
    res, rows = evaluate(items, ans)
    json.dump({"result": res, "rows": rows}, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1))
