"""Repeats small known results of our experiments from the stored rows, and looks after the package itself."""
import csv
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_the_printed_numbers_come_out_again():
    """all numbers that need no file from the web; intervals within the tolerance that the program states"""
    r = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "src", "tables", "recount.py"), "--draws", "500"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    assert " 0 FAIL" in r.stdout and int(r.stdout.strip().splitlines()[-1].split()[0]) >= 50


def test_losses_from_the_stored_answers():
    """loss b of the small model: right with the needed note minus right with both, mean of the two sets"""
    p = os.path.join(ROOT, "results", "losses", "answers_qwen3-1.7b.csv")
    A = {(r["set"], r["question"], r["list"]): r["grade"] == "right" for r in csv.DictReader(open(p, encoding="utf-8"))}
    L = json.load(open(os.path.join(ROOT, "results", "losses", "losses_qwen3-1.7b.json"), encoding="utf-8"))["losses"]
    for loss, one, two in (("b", "needed", "both"), ("c1", "both", "outdated"), ("c0", "needed", "neither")):
        m = []
        for s in ("LongMemEval", "BEAM"):
            ids = {q for x, q, c in A if x == s}
            d = [float(A[s, q, one]) - float(A[s, q, two]) for q in ids if (s, q, one) in A and (s, q, two) in A]
            assert len(d) == L[loss][s]["n"] and abs(np.mean(d) - L[loss][s]["value"]) < 1e-3
            m.append(np.mean(d))
        assert abs(np.mean(m) - L[loss]["mean, equal weights"]["value"]) < 1e-3


def test_every_result_file_is_the_one_that_was_written():
    """sizes and SHA-256 of MANIFEST.tsv"""
    import hashlib
    m = os.path.join(ROOT, "MANIFEST.tsv")
    if not os.path.isfile(m):                                            # inside the notebook only a part of the package lies there
        return
    for line in open(m, encoding="utf-8").read().splitlines()[1:]:
        size, sha, name = line.split("\t")
        b = open(os.path.join(ROOT, name), "rb").read()
        assert len(b) == int(size) and hashlib.sha256(b).hexdigest() == sha, name


def test_no_private_paths_or_addresses():
    """no path of a home folder, no address but that of the corresponding author, nothing that looks like a key"""
    bad = re.compile(r"/ho" + r"me/\w+|/ro" + r"ot/|\bhf_[A-Za-z0-9]{20,}|\bghp_\w{20,}|\bsk-[A-Za-z0-9]{20,}|[\w.+-]+@(?!udc\.edu|example\.(?:com|org|net)\b)[\w-]+\.(?:com|org|net|edu)\b")
    for p in glob.glob(os.path.join(ROOT, "**", "*"), recursive=True):
        if os.path.relpath(p, ROOT).split(os.sep)[0] in ("public", "out"):      # files of others and new results
            continue
        if os.path.isfile(p) and p.endswith((".py", ".md", ".csv", ".json", ".tsv", ".txt", ".cff")):
            m = bad.search(open(p, encoding="utf-8").read())
            assert m is None, (os.path.relpath(p, ROOT), m.group(0))
