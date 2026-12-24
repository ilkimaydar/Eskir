"""Paired comparisons: cluster bootstrap, McNemar, sign-flip over clusters, Holm, Wilson. numpy only."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

SEED = 20261223


def _cluster(clusters: Sequence[Any]) -> tuple[np.ndarray, int]:
    u = {c: i for i, c in enumerate(sorted({str(c) for c in clusters}))}
    return np.array([u[str(c)] for c in clusters]), len(u)


def bootstrap_mean(x: Sequence[float], clusters: Sequence[Any], n_boot: int = 10000, seed: int = SEED) -> dict[str, float]:
    """Mean with a 95 percent percentile interval; whole clusters are drawn."""
    d = paired_bootstrap(x, np.zeros(len(x)), clusters, n_boot, seed)
    return {"mean": d["diff"], "lo": d["lo"], "hi": d["hi"], "n": d["n"], "clusters": d["clusters"]}


def paired_bootstrap(a: Sequence[float], b: Sequence[float], clusters: Sequence[Any], n_boot: int = 10000,
                     seed: int = SEED) -> dict[str, float]:
    """Difference of means a - b over the same questions. Clusters (dialogues) are resampled with replacement; the
    mean of a resample is the sum over its questions divided by their number. Two-sided p = 2 min(P(d* <= 0),
    P(d* >= 0)) with (count + 1) / (n_boot + 1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) != len(clusters):
        raise ValueError("the two methods must answer the same questions")
    ci, K = _cluster(clusters)
    num, den = np.bincount(ci, a - b, K), np.bincount(ci, minlength=K).astype(float)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        w = rng.multinomial(K, np.full(K, 1.0 / K), size=min(1000, n_boot - s)).astype(float)
        d[s:s + len(w)] = (w @ num) / (w @ den)
    eps = 1e-12
    p = 2 * min((np.sum(d <= eps) + 1) / (n_boot + 1), (np.sum(d >= -eps) + 1) / (n_boot + 1))
    return {"diff": float((a - b).mean()), "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)),
            "p": float(min(1.0, p)), "n": len(a), "clusters": K}


def _binom_cdf(k: int, n: int) -> float:
    """P(X <= k) for X ~ Binomial(n, 1/2), in logarithms (safe for large n)."""
    if k < 0:
        return 0.0
    lg = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(lg)
    return min(1.0, math.exp(m) * math.fsum(math.exp(x - m) for x in lg))


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
    """Exact two-sided McNemar test on the discordant pairs, and its mid-p form. It treats questions as independent,
    so it stands beside the cluster bootstrap and does not replace it."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n, k = n10 + n01, min(n10, n01)
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0, "p_mid": 1.0}
    c = _binom_cdf(k, n)
    pk = c - _binom_cdf(k - 1, n)
    return {"a_only": n10, "b_only": n01, "p": min(1.0, 2 * c), "p_mid": min(1.0, 2 * c - pk)}


def signflip(a: Sequence[float], b: Sequence[float], clusters: Sequence[Any], seed: int = SEED,
             n_mc: int = 100000) -> dict[str, float]:
    """Sign-flip test on the mean differences of the clusters (all sign patterns up to 20 clusters, random ones
    beyond): the honest test when there are few dialogues, as in LoCoMo with ten."""
    ci, K = _cluster(clusters)
    x = np.bincount(ci, np.asarray(a, float) - np.asarray(b, float), K) / np.bincount(ci, minlength=K)
    t = abs(x.mean())
    if K <= 20:
        cnt = tot = 0
        for s in range(0, 2 ** K, 65536):
            m = np.arange(s, min(2 ** K, s + 65536))
            sg = 1 - 2 * ((m[:, None] >> np.arange(K)) & 1)
            cnt += int((np.abs(sg @ x) / K >= t - 1e-12).sum())
            tot += len(m)
        p = cnt / tot
    else:
        rng = np.random.default_rng(seed)
        cnt = sum(int((np.abs((1 - 2 * rng.integers(0, 2, (2000, K))) @ x) / K >= t - 1e-12).sum())
                  for _ in range(n_mc // 2000))
        p = (cnt + 1) / (n_mc + 1)
    return {"p": p, "clusters": K, "positive": int((x > 0).sum()), "negative": int((x < 0).sum())}


def holm(p: Sequence[float]) -> list[float]:
    o = sorted(range(len(p)), key=lambda i: p[i])
    adj, run = [0.0] * len(p), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    c, h = (k + z * z / 2) / (n + z * z), z / (n + z * z) * math.sqrt(k * (n - k) / n + z * z / 4)
    return c - h, c + h


def compare(rows: Sequence[dict[str, Any]], reference: str, field: str = "judge", n_boot: int = 10000,
            n_flip: int = 100000) -> list[dict[str, Any]]:
    """Every method against `reference` on the questions both answered; p-values corrected by Holm over the family."""
    by: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["method"], {})[r["qid"]] = r
    ref, out = by[reference], []
    for m in by:
        if m == reference:
            continue
        q = sorted(set(by[m]) & set(ref))
        a, b = [float(by[m][i][field]) for i in q], [float(ref[i][field]) for i in q]
        cl = [ref[i]["cluster"] for i in q]
        out.append({"method": m, "reference": reference, "field": field, "mean": float(np.mean(a)),
                    "mean_reference": float(np.mean(b)), "boot": paired_bootstrap(a, b, cl, n_boot),
                    "mcnemar": mcnemar(np.array(a) > 0.5, np.array(b) > 0.5), "signflip": signflip(a, b, cl, n_mc=n_flip)})
    for k in ("boot", "mcnemar", "signflip"):
        for r, p in zip(out, holm([x[k]["p"] for x in out])):
            r[k]["p_holm"] = p
    return out
