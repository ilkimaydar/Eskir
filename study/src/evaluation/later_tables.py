#!/usr/bin/env python3
"""Tables of the counts made after the runs, laid out from their result files: upg_tab_*.csv from upg.json and upg_test_kinds.json (plans/PLAN_UPG_MEM.md),
ref2_tab_*.csv from ref2.json (plans/PLAN_REF2_MEM.md). No model runs, nothing is counted anew.
Usage: python3 -B later_tables.py FOLDER NEW_FOLDER      FOLDER holds the three .json files (stored copies: results/paper)"""
import csv
import json
import os
import sys

SOURCE, DEST = sys.argv[1], sys.argv[2]
MODELS = (("q8b", "Qwen3-8B"), ("phi4", "phi-4"))
SETS = (("real", "Real histories", "Real"), ("validmem", "ValidMem", "ValidMem"), ("memora", "Memora", "Memora"))
PAIRS = tuple((s, short) for s, _, short in SETS)


def write_upg(name, fields, rows):
    with open(os.path.join(DEST, name), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def sign(text):
    return text.replace("-", "\u2212")


def upg_tables(d, t):
    pct = lambda v: f"{100 * v:.0f}"
    # what the test and the two routers got right
    rows = []
    for s, _, short in SETS:
        for m, mn in MODELS:
            r = {"set": short, "model": mn}
            for what in ("outdated", "current", "unrelated"):
                x, y = t.get(f"{m}.{s}.arrive.{what}"), t.get(f"{m}.{s}.ask.{what}")
                r[what] = f"{pct(x['share'])} / {pct(y['share'])}" if x else "--"
            R = d["components"]["router"]
            for err in ("r1", "r2"):
                r[err] = f"{pct(R[f'{m}.{s}.with the day'][err + '_share'])} / {pct(R[f'{m}.{s}.date rule'][err + '_share'])}"
            rows.append(r)
    write_upg("upg_tab_parts.csv", list(rows[0]), rows)
    # what each part adds
    names = {"test at the question, no router": "Test when asked, not on arrival, no router",
             "test at the question, date rule": "Same, both with the date rule",
             "test at the question, model as router": "Same, both with the model as router",
             "router: date rule": "Date rule as router, added to close at once",
             "router: model": "Model as router, added to close at once",
             "router: true type of question": "True type of question, added to close at once",
             "printed marks in place of hiding": "Printed marks in place of hiding by the date rule",
             "only listed kinds, closing at once": "Close listed kinds instead of all *",
             "only listed kinds, mark and route": "Mark listed kinds instead of all, model router *"}
    rows = [{"part": names[a["component"]], "value": f"{a['value']:+.1f}", "interval": sign(f"{a['lo']:+.1f} to {a['hi']:+.1f}"), "range": sign(f"{a['least']:+.1f} to {a['most']:+.1f}")} for a in d["ablation"]]
    write_upg("upg_tab_ablation.csv", ["part", "value", "interval", "range"], rows)
    # the families of six comparisons
    label = {"F1": "Date rule marks \u2212 close", "F2": "Model-router marks \u2212 close", "F3": "Printed marks \u2212 show all", "F4": "Date rule marks \u2212 show all",
             "F5": "Test and route \u2212 show all", "F6": "Hiding by labels \u2212 show all"}
    sn = {s: short for s, _, short in SETS}
    mn = dict(MODELS)
    pv = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    rows = []
    for k, fam in d["multiplicity"].items():
        for c in fam["cases"]:
            rows.append({"compared": label[k], "set": sn[c["set"]], "model": mn[c["model"]], "value": f"{c['value']:+.1f}", "interval": sign(f"{c['lo']:+.1f} to {c['hi']:+.1f}"), "p": pv(c["p"]), "holm": pv(c["p_holm"])})
    write_upg("upg_tab_multiplicity.csv", list(rows[0]), rows)
    # choice at equal budget
    rows = []
    for pool, pname in (("primary", "Seven designs"), ("paper_pool", "Five designs")):
        for n, x in d["budget"][pool]["n"].items():
            if n in ("4", "8"):
                continue
            ci = x.get("ci") or d["budget"][pool]["ci"][n]
            rows.append({"pool": pname, "n": "all" if n == "all" else n, "acost": f"{x['answers_cost']:.0f}", "asample": f"{x['answers_sample']:.0f}",
                         "cost": f"{x['cost']:.2f} ({ci['cost'][0]:.2f} to {ci['cost'][1]:.2f})", "sample": f"{x['sample']:.2f} ({ci['sample'][0]:.2f} to {ci['sample'][1]:.2f})",
                         "pooled": f"{x['cost_pooled']:.2f}", "show": f"{x['show']:.2f}"})
    write_upg("upg_tab_budget.csv", list(rows[0]), rows)
    # losses carried from one source to another
    rows = []
    order = (("development", "development sets"), ("own of real", "real histories"), ("own of validmem", "ValidMem"), ("own of memora", "Memora"))
    for s, sname, _ in SETS:
        for key, lname in order:
            r = {"set": sname, "losses": lname}
            for m, _mn in MODELS:
                x = d["transfer"][f"{m}.{s}.{key}"]
                r[f"{m}_error"], r[f"{m}_ratio"] = f"{x['error']:.1f}", f"{x['error'] / x['nothing']:.2f}"
            rows.append(r)
    write_upg("upg_tab_transfer.csv", list(rows[0]), rows)


def write(name, rows):
    with open(os.path.join(DEST, name), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sign(text):
    return text.replace("-", "\u2212")


def origin(d):
    """past questions by who wrote them: what the date rule and the model as router make of them, and right answers by design"""
    R, rows = d["R1"], []
    for s, who, theirs in (("real", "Real histories, ours", "study"), ("validmem", "ValidMem, ours", "study"), ("validmem", "ValidMem, its authors'", "authors"), ("memora", "Memora, ours", "study")):
        for m, mn in MODELS:
            parts = [R[k] for k in (f"{m}.{s}.{theirs}.compared", f"{m}.{s}.{theirs}.losses") if k in R]
            n = sum(p["n"] for p in parts)
            right = {k: sum(p["right"][k] for p in parts) for k in ("P", "A", "B|with the day", "B|date rule", "G")}
            rows.append({"who": who, "model": mn, "n": n, "date": sum(p["date rule takes for past"] for p in parts), "present": sum(p["model reads as present"] for p in parts),
                         "show": right["P"], "close": right["A"], "bmodel": right["B|with the day"], "bdate": right["B|date rule"], "print": right["G"]})
    write("ref2_tab_origin.csv", rows)
    return rows


def anatomy(d):
    names = (("now.arrival", "Present", "on arrival"), ("now.question", "Present", "at the question"), ("past.arrival", "Past", "on arrival"), ("past.question", "Past", "at the question"),
             ("other.arrival", "Other", "on arrival"), ("other.question", "Other", "at the question"), ("all", "All", "both"))
    rows = []
    for key, kind, when in names:
        a, b = d["R3"][f"other sets.{key}"], d["R3"][f"own.{key}"]
        rows.append({"kind": kind, "when": when, "cells": a["cells"], "move": f"{a['measured']:.1f}", "error": f"{a['error']:.1f}", "ratio": f"{a['ratio']:.2f}",
                     "omove": f"{b['measured']:.1f}", "oerror": f"{b['error']:.1f}", "oratio": f"{b['ratio']:.2f}"})
    write("ref2_tab_anatomy.csv", rows)


def ceiling(d):
    rows = []
    for s, sn in PAIRS:
        for m, mn in MODELS:
            x = d["R7"][f"{m}.{s}"]
            hide = max(v for k, v in x["gains"].items() if k != "G")
            rows.append({"set": sn, "model": mn, "n": x["present"], "s": f"{x['spoilt by an outdated note, percent']:.1f}", "b": sign(f"{x['b by labels']:.1f}"),
                         "ceiling": f"{x['ceiling']:.1f}", "best": sign(f"{hide:+.1f}"), "print": sign(f"{x['gains']['G']:+.1f}")})
            assert not x["hiding designs above the ceiling"]
    write("ref2_tab_ceiling.csv", rows)


def equal(d):
    rows = []
    for n, x in d["R6"]["n"].items():
        iv = lambda v, i: f"{v:.1f} ({i[0]:.1f} to {i[1]:.1f})"
        rows.append({"n": n, "ns": x["sample facts at equal answers"], "cost": iv(x["cost model"], x["cost model interval"]),
                     "acc": iv(x["measured accuracy"], x["measured accuracy interval"]), "diff": sign(iv(x["difference"], x["difference interval"]))})
    write("ref2_tab_equal.csv", rows)


def multiplicity(d):
    """the comparisons of upg_tab_multiplicity.csv and, behind them, the three families counted in ref2_counts.py"""
    label = {"close - show": "Close \u2212 show all", "marks model - show": "Model-router marks \u2212 show all", "printed - marks date rule": "Printed marks \u2212 date rule marks"}
    with open(os.path.join(DEST, "upg_tab_multiplicity.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sn, mn = dict(PAIRS), dict(MODELS)
    pv = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    for k, name in label.items():
        for c in d["R2"][k]["cases"]:
            rows.append({"compared": name, "set": sn[c["set"]], "model": mn[c["model"]], "value": f"{c['value']:+.1f}", "interval": sign(f"{c['lo']:+.1f} to {c['hi']:+.1f}"), "p": pv(c["p"]), "holm": pv(c["p_holm"])})
    write("ref2_tab_multiplicity.csv", rows)


def load(name):
    with open(os.path.join(SOURCE, name), encoding="utf-8") as f:
        return json.load(f)


os.makedirs(DEST, exist_ok=True)
upg_tables(load("upg.json"), load("upg_test_kinds.json"))
d = load("ref2.json")
origin(d)
anatomy(d)
ceiling(d)
equal(d)
multiplicity(d)
print(sum("_tab_" in f for f in os.listdir(DEST)), "tables in", DEST)
