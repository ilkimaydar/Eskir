"""Writes the values that a figure draws into its audit record, one series for each kind of mark, so that the audit can compute them again. The scripts of the figures hand over
the same numbers that they plot. Usage: from series import put; put(stem, [(name, xs, ys), ...]) after figstyle.save"""
import json


def put(stem, series):
    p = stem + ".audit.json"
    d = json.load(open(p, encoding="utf-8"))
    d["artists"] = {"series": [{"name": n, "kind": "points", "x": [str(v) if isinstance(v, str) else float(v) for v in x], "y": [float(v) for v in y]} for n, x, y in series]}
    json.dump(d, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
