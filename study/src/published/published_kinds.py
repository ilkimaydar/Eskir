"""Does the category of a fact change how often it is switched off? Counted in the finished stores of Fortunate Recall (arXiv 2609.10413, Zenodo
record 20067778, CC BY 4.0; read by MEM-17c; no model runs). Its rule: a new fact of the same slot switches off the active ones from confidence
0.80 on, in five categories whose facts "accumulate" only from 0.95 on. Copies of assistant turns are left out. Intervals: stores resampled.
Usage: python3 -B published_kinds.py <stores.json> <out.json>"""
import json
import sys

import numpy as np

ADDS_UP = ("IDENTITY_SELF_CONCEPT", "RELATIONAL_BONDS", "HOBBIES_RECREATION", "INTELLECTUAL_INTERESTS", "HEALTH_WELLBEING")


def main():
    O = json.load(open(sys.argv[1], encoding="utf-8"))
    F, C, R = O["fields"], O["categories"], {}
    for part, S in O["stores"].items():
        T = np.zeros((len(S), len(C), 4))                     # facts, switched off, confidence of at least 0.95, facts whose slot was taken by an active fact before
        for n, rows in enumerate(S.values()):
            on = {}
            for r in rows:
                e = dict(zip(F, r))
                if str(e["id"]).startswith("raw_"):
                    continue
                c, s = e["category"], tuple(e["slot"]) if e["slot"] else None
                T[n, c] += (1, not e["active"], (e["confidence"] or 0) >= 0.95, bool(s and on.get(s)))
                if s:
                    if (e["confidence"] or 0) >= (0.95 if C[c] in ADDS_UP else 0.80):
                        on[s] = []
                    on.setdefault(s, []).append(e["id"])
        W = np.random.default_rng(20261224).multinomial(len(S), [1 / len(S)] * len(S), 10000).astype(float)
        out = R[part] = {}
        groups = {c: [i] for i, c in enumerate(C)} | {"ACCUMULATE (five categories)": [C.index(c) for c in ADDS_UP if c in C], "REPLACE (the other five)": [i for i, c in enumerate(C) if c not in ADDS_UP and c != "OTHER"]}
        for g, ix in groups.items():
            x = T[:, ix].sum(1)
            if not x[:, 0].sum():
                continue
            b = (W @ x[:, 1]) / np.maximum(W @ x[:, 0], 1)
            out[g] = {"facts": int(x[:, 0].sum()), "switched off": int(x[:, 1].sum()), "share off": round(float(x[:, 1].sum() / x[:, 0].sum()), 4), "interval": [round(float(np.quantile(b, u)), 4) for u in (0.025, 0.975)],
                      "confidence of at least 0.95": round(float(x[:, 2].sum() / x[:, 0].sum()), 4), "meets an active fact of its slot": round(float(x[:, 3].sum() / x[:, 0].sum()), 4)}
        a, z = (T[:, groups[g]].sum(1) for g in ("ACCUMULATE (five categories)", "REPLACE (the other five)"))
        d = (W @ a[:, 1]) / (W @ a[:, 0]) - (W @ z[:, 1]) / (W @ z[:, 0])
        out["difference, accumulate minus replace"] = [round(float(a[:, 1].sum() / a[:, 0].sum() - z[:, 1].sum() / z[:, 0].sum()), 4), [round(float(np.quantile(d, u)), 4) for u in (0.025, 0.975)]]
        print("\n" + part)
        for g, v in out.items():
            print("  %-40s %s" % (g, v))
    json.dump(R, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
