#!/usr/bin/env python3
"""Checks the software: self test, modules equal to those of the experiments, stored predictions made again by the package, unit tests of the experiments, recount of
the printed numbers, tables and figures from the result files. About a minute."""
import csv
import json
import os
import re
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


def read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f) if path.endswith(".json") else list(csv.DictReader(f))


def near(a, b):
    """the same content; numbers may differ in the last digits between versions of Python and numpy"""
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(near(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(near, a, b))
    try:
        return a == b or abs(float(a) - float(b)) <= 1e-6 * max(1, abs(float(a)))
    except (TypeError, ValueError):
        return False


def main():
    r = run("-m", "eskir.selftest")
    check("self test", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    check("the model, the promised limit and every design of the memory against their definitions, on questions and notes that hypothesis draws", r.returncode == 0, r.stdout.strip().split("\n")[-1] + (r.stdout[-800:] + r.stderr[-400:] if r.returncode else ""))
    r = run("sync_metadata.py", "--check")
    check("name, author, version and addresses are the same in all files", r.returncode == 0, r.stdout.strip())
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
    with tempfile.TemporaryDirectory() as d:                              # differences between the designs, the figure that compares them, the run with exchanged dates: from the stored rows, no model
        r = [run(f"src/evaluation/{f}.py", d, cwd=os.path.join(ROOT, "study")) for f in ("contrasts", "twins", "eager_lazy")]
        made = sorted(os.listdir(d))
        same = [f for f in made if near(read(os.path.join(d, f)), read(os.path.join(ROOT, "study", "results", "paper", f)))]
        check("comparisons of the designs and of exchanged dates made again from the stored rows", len(made) == len(same) == 3 and not any(x.returncode for x in r), f"{len(same)} of {len(made)} files equal the stored ones" + "".join(x.stderr[-300:] for x in r if x.returncode))
    with tempfile.TemporaryDirectory() as d:                              # the two larger models, from their stored answers: the rules of the plan, a second count of what decides, the tables; no model runs
        study, stored = os.path.join(ROOT, "study"), "results/reading/MEM-51"
        r = [run("src/evaluation/eval_51.py", stored, f"{d}/m", cwd=study), run("src/evaluation/second_count_51.py", stored, f"{d}/m/numbers.json", cwd=study), run("src/evaluation/large.py", f"{d}/l", cwd=study)]
        made = [(f"{d}/m/{f}", f"{study}/{stored}/{f}") for f in ("numbers.json", "rows.csv")] + [(f"{d}/l/{f}", f"{study}/results/paper/{f}") for f in (sorted(os.listdir(f"{d}/l")) if os.path.isdir(f"{d}/l") else []) if f.endswith(".csv")]
        r.append(run("src/evaluation/order.py", f"{d}/o", cwd=study))     # the run on dates and places
        made += [(f"{d}/o/{f}", f"{study}/results/paper/{f}") for f in ("order_table.csv", "order_rows.csv")]
        same = sum(os.path.isfile(a) and near(read(a), read(b)) for a, b in made)
        count = r[1].stdout.strip().split("\n")[-1]
        check("two larger models, and dates or places: evaluation, second count and tables made again from the stored answers", same == len(made) == 10 and count.endswith("differ: 0") and not any(x.returncode for x in r),
              f"{same} of {len(made)} files equal the stored ones, {count}" + "".join(x.stderr[-300:] for x in r))
    with tempfile.TemporaryDirectory() as d:                              # needed notes that hiding lets into the list: three counts, each with lines of its own, from the stored candidate lists; no model runs
        study, room = os.path.join(ROOT, "study"), "results/reading/MEM-53"
        r = [run("src/evaluation/count_room.py", room, d, cwd=study), run("src/evaluation/second_count_53.py", room, "results/reading/MEM-51", cwd=study), run("src/evaluation/third_count_53.py", cwd=study)]
        good, n = not any(x.returncode for x in r), 0
        if good:
            new, old = (read(os.path.join(f, "room.json")) for f in (d, f"{study}/results/paper"))
            n = old["counts"]["memora"]["present"]["needed note comes into view once the outdated notes are hidden"]
            with open(f"{study}/{room}/third_count.txt", encoding="utf-8") as f:
                numbers = [[float(x) for x in re.findall(r"-?\d+(?:\.\d*)?", t)] for t in (r[2].stdout, f.read())]
            good = new["counts"] == old["counts"] and new["check"] == old["check"] and near(read(f"{d}/room_questions.csv"), read(f"{study}/results/paper/room_questions.csv")) and len(numbers[0]) == len(numbers[1]) and all(abs(a - b) < 0.011 for a, b in zip(*numbers))
        check("needed notes that hiding lets into the list, counted three times from the stored lists", good, f"{n} of 150 questions about the present" + "".join(x.stderr[-300:] for x in r))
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
