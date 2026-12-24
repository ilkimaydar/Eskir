"""The fact "version V of product P is supported": how often does it still hold when the next version is released?
Source: endoflife.date (MIT licence), one file per product with the release cycles, their release day and the day on which
support ends (`eol`: a day; false = not ended today; true = ended, day unknown). A pair is a cycle and the next one of the same
product that was released on a later day. "Supported" means until `eol`, that is, including the time of security fixes only.
Pairs without a known end are left out and counted. Intervals: 10,000 resamples of products.
Usage: python3 -B endoflife.py <archive of the master branch, tar.gz> <out.json> <day on which it was read, YYYY-MM-DD>"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import tarfile
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import yaml


def as_day(x: Any) -> dt.date | None:
    if isinstance(x, dt.datetime):
        return x.date()
    if isinstance(x, dt.date):
        return x
    try:
        return dt.date.fromisoformat(str(x)[:10])
    except ValueError:
        return None


def cycles(text: str) -> list[tuple[dt.date, Any, str]]:
    head = text.split("\n---", 1)[0].removeprefix("---").lstrip("\n")
    d = yaml.safe_load(head)
    out = [(as_day(r.get("releaseDate")), r.get("eol"), str(r.get("releaseCycle"))) for r in d.get("releases") or [] if isinstance(r, dict)]
    return sorted(((a, e, c) for a, e, c in out if a), key=lambda r: r[0])


def pairs(rs: list[tuple[dt.date, Any, str]], today: dt.date) -> list[tuple[str, int | None, bool | None]]:
    """(outcome at the next release, days of support left then, still supported a year later)"""
    out = []
    for i, (_, eol, _) in enumerate(rs):
        nxt = next((r[0] for r in rs[i + 1:] if r[0] > rs[i][0]), None)
        if nxt is None:
            continue
        year = nxt + dt.timedelta(days=365)
        if eol is False:
            out.append(("still true", None, True if year <= today else None) if nxt <= today else ("next release lies ahead", None, None))
        elif eol is True or as_day(eol) is None:
            out.append(("end unknown", None, None))
        else:
            left = (as_day(eol) - nxt).days                                     # type: ignore[operator]
            out.append(("still true" if left > 0 else "ended that day" if left == 0 else "ended before", left, left > 365))
    return out


def main(src: str, dst: str, read_on: str) -> None:
    today = dt.date.fromisoformat(read_on)
    P: dict[str, list[tuple[str, int | None, bool | None]]] = {}
    with tarfile.open(src) as t:
        for m in t:
            if m.isfile() and "/products/" in m.name and m.name.endswith(".md"):
                f = t.extractfile(m)
                assert f is not None
                P[m.name.rsplit("/", 1)[-1][:-3]] = pairs(cycles(f.read().decode("utf-8", "replace")), today)
    keep = {p: [x for x in v if x[0] in ("still true", "ended that day", "ended before")] for p, v in P.items()}
    keep = {p: v for p, v in keep.items() if v}
    names = sorted(keep)
    A = np.array([[sum(x[0] == "still true" for x in keep[p]), len(keep[p]), sum(x[2] is True for x in keep[p]), sum(x[2] is not None for x in keep[p])] for p in names], float)
    B = A[np.random.default_rng(20261224).integers(0, len(names), (10000, len(names)))].sum(1)
    ci = lambda a, b: [round(float(v), 4) for v in np.quantile(B[:, a] / B[:, b], [0.025, 0.975])]          # noqa: E731
    tot, by = A.sum(0), defaultdict(int)
    for v in P.values():
        for k, n in Counter(x[0] for x in v).items():
            by[k] += n
    left = [x[1] for v in keep.values() for x in v if x[0] == "still true" and x[1] is not None]
    res = {"source": "https://codeload.github.com/endoflife-date/endoflife.date/tar.gz/refs/heads/master", "licence": "MIT", "read on": read_on, "sha256": hashlib.sha256(open(src, "rb").read()).hexdigest(),
           "products read": len(P), "outcomes": dict(by), "pairs": int(tot[1]), "products with a pair": len(names),
           "still supported at the next release": [round(tot[0] / tot[1], 4), *ci(0, 1)], "still supported a year after the next release": [round(tot[2] / tot[3], 4), *ci(2, 3)], "pairs with a known state a year later": int(tot[3]),
           "mean over products": round(float((A[:, 0] / A[:, 1]).mean()), 4), "products where closing is always wrong": round(float((A[:, 0] == A[:, 1]).mean()), 4),
           "days of support left, median and quartiles": [float(np.median(left)), *map(float, np.quantile(left, [0.25, 0.75]))]}
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
