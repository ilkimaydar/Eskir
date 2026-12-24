#!/usr/bin/env python3
"""Checks the software: self test, modules equal to those of the experiments, stored predictions made again by the package, unit tests of the experiments, recount of
the printed numbers, tables and figures from the result files. About a minute."""
import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
DONE = []


def check(name, good, more=""):
    DONE.append(bool(good))
    print(f"{'PASS' if good else 'FAIL'}  {name} {more}", flush=True)


def run(*cmd, cwd=ROOT):
    return subprocess.run([sys.executable, "-B", *cmd], cwd=cwd, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def main():
    r = run("-m", "eskir.selftest")
    check("self test", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    r = run("sync_metadata.py", "--check")
    check("title, authors, version and addresses are the same in all files", r.returncode == 0, r.stdout.strip())
    import importlib
    import pkgutil

    import eskir as package
    names = [m.name for m in pkgutil.walk_packages(package.__path__, "eskir.") if not m.name.endswith("selftest")]
    check("every module of the package can be loaded", all(importlib.import_module(n) for n in names), f"{len(names)} modules")
    for f in ("waiting.py", "limit.py"):
        same = open(os.path.join(ROOT, "eskir", f), encoding="utf-8").read() == open(os.path.join(ROOT, "study", "src", "reading", "qtime", f), encoding="utf-8").read()
        check(f"eskir/{f} is the module of the experiments", same)
    from eskir import Rates, Reader, foretell
    P = os.path.join(ROOT, "study", "results", "published", "PUB2")
    small, large = (json.load(open(os.path.join(P, f), encoding="utf-8")) for f in ("published_account.json", "stale_readers.json"))
    b, c1 = small["losses (A), b and c1"]["qwen2.5:14b"]
    n = far = 0
    for x in csv.DictReader(open(os.path.join(ROOT, "results_eskir", "tables", "dots.csv"), encoding="utf-8")):
        if x["study"].endswith("150 facts"):
            reader = Reader(b=b, c=0, c0=0, c1=c1)
        else:
            q = large["rows"][f"{'glm-4.6' if x['reader'].startswith('GLM') else 'qwen2.5:14b'}, {x['print']}"]
            reader = Reader(b=q["b"]["value"], c=0, c0=0, c1=q["c1"]["value"])
        n += 1
        far += abs(100 * foretell(Rates(float(x["p1"]), float(x["p2"]), 0, 0), reader) - float(x["predicted"])) > 0.1
    check("stored predictions for published memories come out again", n > 0 and far == 0, f"{n - far} of {n}")
    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", "-k", "not printed_numbers", cwd=os.path.join(ROOT, "study"))
    check("unit tests of the experiments", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    r = run("src/tables/recount.py", cwd=os.path.join(ROOT, "study"))
    check("printed numbers counted again with other code", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    if r.returncode:
        print("\n".join(x for x in r.stdout.split("\n") if x.startswith("FAIL")))
    with tempfile.TemporaryDirectory() as d:
        r = run("export_eskir_tables.py", "--out", d)
        check("tables", r.returncode == 0 and os.path.getsize(os.path.join(d, "tables.md")) > 300, r.stdout.strip())
        same = open(os.path.join(d, "tables.md"), encoding="utf-8").read() == open(os.path.join(ROOT, "results_eskir", "tables", "tables.md"), encoding="utf-8").read()
        check("tables equal the stored ones", same)
        r = run("plot_eskir_figures.py", "--out", d)
        check("figures", r.returncode == 0, f"{sum(f.endswith('.pdf') for f in os.listdir(d))} drawn" + (r.stdout[-600:] if r.returncode else ""))
    print(f"{sum(DONE)} of {len(DONE)} checks passed")
    return 0 if all(DONE) else 1


if __name__ == "__main__":
    sys.exit(main())
