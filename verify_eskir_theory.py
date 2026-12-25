#!/usr/bin/env python3
"""Checks the statements of our experiments by numbers: every proposition behind the method is counted question by question on random small cases, in exact fractions
where possible (study/src/theory/check_theory6.py), and the result must be the stored one. Half a minute."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(os.path.join(ROOT, "study", "src", "theory", "check_theory6.py"), d)
        r = subprocess.run([sys.executable, "-B", "check_theory6.py"], cwd=d, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return 1
        new = json.load(open(os.path.join(d, "check_theory6.json"), encoding="utf-8"))
    old = json.load(open(os.path.join(ROOT, "study", "results", "theory", "check_theory6.json"), encoding="utf-8"))
    bad = 0
    for k, v in new.items():
        same = v == old.get(k)
        bad += not same
        print(f"{'PASS' if same else 'FAIL'}  {k}: {json.dumps(v)[:160]}")
    print(f"{len(new) - bad} statements give the stored counts, {bad} do not")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
