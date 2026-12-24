"""Second part of the check on published answers (PLAN_PUB2b.md): GLM-4.6 and Qwen2.5-14B on the seven rules of StaleBench, 468 facts, without and with the
year printed. The lists come from the notebook MEM-17f_stale_lists, the answers from the released cache; no model runs here.
Beside the rates by label (the release looks for the name of a value anywhere in the list) stand the rates by sentence (is the statement of the current value itself in
the list, is a replaced statement of the same fact): asked for by the design step on finding T9 of the second program, added after the first look; the two may differ, because another
person's sentence can name the same team or party.
Usage: python3 -B stale_readers.py <executed notebook of MEM-17f, or a json file> <folder release> <templama.py> <out.json> [--boot 10000]"""
import gzip
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from account_mem11 import parts                                             # noqa: E402
from published_account import BOTH, ci, facts_of, made_lists, names, patterns, verdict          # noqa: E402

README = {"qwen2.5:14b": {"cosine-rag": 0.558, "time-rerank": 0.329, "reconsolidation": 0.874, "lexical-key": 0.979, "fuzzy-read-key": 0.327, "fuzzy-rw-key": 0.983, "keep-latest-oracle": 0.985},
          "glm-4.6": {"cosine-rag": 0.611, "time-rerank": 0.677, "reconsolidation": 0.872, "lexical-key": 0.974, "fuzzy-read-key": 0.684, "fuzzy-rw-key": 0.979, "keep-latest-oracle": 0.981}}
CHANGE = ("reconsolidation", "lexical-key", "fuzzy-rw-key", "keep-latest-oracle")          # rules that change which versions are shown


def main():
    src, rel, pat, out = sys.argv[1:5]; boot = int(sys.argv[6]) if len(sys.argv) > 6 else 10000
    if src.endswith(".ipynb"):
        t = "\n".join("".join(o.get("text", [])) for c in json.load(open(src, encoding="utf-8"))["cells"] for o in c.get("outputs", []))
        G = json.loads(re.search(r"===RESULT_JSON_BEGIN===\n(.*?)\n===RESULT_JSON_END===", t, re.S)[1])
    else:
        G = json.load(open(src))
    rng = np.random.default_rng(20261224); facts = facts_of(rel, patterns(pat)); N = len(facts)
    S = [json.loads(x) for x in open(os.path.join(rel, "statements_anchored_test.jsonl"), encoding="utf-8")]
    K = [json.loads(x) for x in open(os.path.join(rel, "key_anchored_test.jsonl"), encoding="utf-8")]
    cache = {}
    with gzip.open(os.path.join(rel, "llm_cache.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); cache.setdefault(r["model"], {})[r["prompt"]] = r["text"]
    H = (np.argsort(rng.random((boot, N)), 1) < N // 2).astype(float); W = 1 - H
    draw = np.stack([np.bincount(x, minlength=N) for x in rng.integers(0, N, (boot, N))]).astype(float)
    R = {"source": G.get("name"), "slots": G["slots"], "facts": N, "check": {}, "rows": {}}
    for dates in (False, True):
        made, _, _ = made_lists(facts, cache, dates)
        for m in README:
            state, right, miss, sent = {}, {}, {}, {}
            for rule, ls in G["lists"].items():
                st, ok, lost = [], [], 0
                for f, ids in zip(facts, ls):
                    x = [S[i] for i in ids]
                    p = "Memories:\n" + "\n".join(f"{n}. " + (f"[{s['year']}] " if dates else "") + s["text"] for n, s in enumerate(x, 1)) + f"\n\nQuestion: {f['question']}\nAnswer using only the memories above. Reply with the answer only, no explanation."
                    a = cache[m].get(p); lost += a is None
                    cur, old = any(names(s["text"], f["gold"]) for s in x), any(names(s["text"], v) for s in x for v in f["old"])
                    st.append("lost" if not cur else "both" if old else "clean"); ok.append(np.nan if a is None else float(verdict(a, f["gold"], f["old"]) == "right"))
                state[rule], right[rule], miss[rule] = np.array(st), np.array(ok), lost
                has = [({S[i]["id"] for i in ids} & set(k["current_ids"]), {S[i]["id"] for i in ids} & (set(k["fact_ids"]) - set(k["current_ids"]))) for ids, k in zip(ls, K)]
                sent[rule] = np.array(["lost" if not now else "both" if old else "clean" for now, old in has])
            key = f"{m}, {'year printed' if dates else 'no dates'}"
            R["check"][key] = {"prompts not in the cache": miss, "right": {r: round(float(np.nanmean(v)), 4) for r, v in right.items()}, **({} if dates else {"same as in their README": {r: abs(round(float(np.nanmean(right[r])), 3) - v) < 0.0011 for r, v in README[m].items()}})}
            if any(miss.values()):
                print(key, "lists are not all theirs:", miss)
            c = (state["cosine-rag"] == "both") & ~np.isnan(np.stack(list(right.values()))).any(0); base = right["cosine-rag"]
            b1, c11 = np.full(N, np.nan), np.full(N, np.nan)                 # losses by fact from the made lists
            for i in range(N):
                g = lambda n, i=i: float(made[m, n][i] == "right") if i in made.get((m, n), {}) else np.nan       # noqa: E731
                mix = np.mean([g(n) for n in BOTH]); b1[i], c11[i] = g("current alone") - mix, mix - g("outdated alone")
            z = lambda w, v: (w @ np.nan_to_num(v)) / np.maximum(w @ (~np.isnan(v)).astype(float), 1e-9)           # noqa: E731
            hb, hc = np.maximum(z(H, b1), 0), np.maximum(z(H, c11), 0)
            rows = {}
            for rule in right:
                if rule == "cosine-rag":
                    continue
                fr, hi, d = (state[rule] == "clean") & c, (state[rule] == "lost") & c, (right[rule] - base) * c
                k = c.sum(); p1, p2, meas = fr.sum() / k, hi.sum() / k, d.sum() / k
                pred = max(np.nanmean(b1), 0) * p1 - max(np.nanmean(c11), 0) * p2
                q = lambda w, v: (w @ np.nan_to_num(v * c)) / np.maximum(w @ c.astype(float), 1e-9)                # noqa: E731
                half = hb * q(W, fr.astype(float)) - hc * q(W, hi.astype(float)); mh = q(W, right[rule] - base)
                lb = (right["keep-latest-oracle"] - base)[c].mean(); s = parts(d[c], fr[c], hi[c], pred, float(lb), float(base[c].mean()))
                bo = q(draw, right[rule] - base)
                s1, s2 = ((sent[rule] == "clean") & c).sum() / k, ((sent[rule] == "lost") & c).sum() / k; ps = max(np.nanmean(b1), 0) * s1 - max(np.nanmean(c11), 0) * s2
                rows[rule] = {"tested": rule in CHANGE, "n": int(k), "p1": round(float(p1), 4), "p2": round(float(p2), 4), "predicted": round(100 * float(pred), 1), "measured": round(100 * float(meas), 1), "low": round(100 * float(np.quantile(bo, 0.025)), 1), "high": round(100 * float(np.quantile(bo, 0.975)), 1),
                              "p1 by sentence": round(float(s1), 4), "p2 by sentence": round(float(s2), 4), "predicted by sentence": round(100 * float(ps), 1), "current sentence gone, its value named elsewhere": int(((sent[rule] == "lost") & (state[rule] != "lost") & c).sum()),
                              "error, losses from one half, score on the other": round(100 * float(np.abs(mh - half).mean()), 2), "of 'nothing changes' there": round(100 * float(np.abs(mh).mean()), 2), **{x: round(100 * y, 1) for x, y in s.items() if x != "losses and covariance"}}
            t = [v for r, v in rows.items() if r in CHANGE[:3]]
            R["rows"][key] = {"b": ci(b1[~np.isnan(b1)], rng, boot), "c1": ci(c11[~np.isnan(c11)], rng, boot), "right with the base": round(100 * float(base[c].mean()), 1), "designs": rows, "three overwriting rules, mean error": {"account": round(float(np.mean([v["error, losses from one half, score on the other"] for v in t])), 2), "nothing changes": round(float(np.mean([v["of 'nothing changes' there"] for v in t])), 2)}}
    json.dump(R, open(out, "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
