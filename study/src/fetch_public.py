"""Fetches the public files that the programs in published/ and tables/ read, from their official addresses and at the versions that the manuscript used, and
compares size and SHA-256 with data_files.csv. Nothing is taken from anywhere else and nothing needs a login.
Usage: python3 fetch_public.py FOLDER [group ...]      groups: stalebench (54 MB), merge-accountability (1 MB), memfsm (11 MB), obsolete-facts (0.3 MB, for published_losses.py), post-graph-rag (6 MB, for published_match.py)
The sets that the programs in reading/ and facts/ need are fetched by reading/loaders.py, which holds the same kind of table."""
import csv
import hashlib
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def table():
    for p in (os.path.join(HERE, "..", "data_files.csv"), os.path.join(HERE, "data_files.csv")):
        if os.path.isfile(p):
            return [r for r in csv.DictReader(open(p, encoding="utf-8")) if r["target"]]
    raise SystemExit("data_files.csv is missing")


def fetch(r, folder):
    p = os.path.join(folder, r["target"])
    if not (os.path.isfile(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == r["sha256"]):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        for i in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(r["address"], headers={"User-Agent": "research-notebook/1.0"}), timeout=120) as f:
                    b = f.read()
                break
            except OSError as e:
                if i == 4:
                    raise
                print("again:", r["target"], e, flush=True)
                time.sleep(4 * 2 ** i)
        h = hashlib.sha256(b).hexdigest()
        if h != r["sha256"]:
            raise SystemExit(f"{r['target']}: SHA-256 {h} is not the one of the paper ({r['sha256']}); the file at the source has changed")
        with open(p, "wb") as f:
            f.write(b)
    return os.path.getsize(p)


def main():
    folder, *groups = sys.argv[1:]
    R = [r for r in table() if not groups or r["group"] in groups]
    t = time.time()
    with ThreadPoolExecutor(6) as ex:
        n = list(ex.map(lambda r: fetch(r, folder), R))
    print(f"{len(R)} files, {sum(n):,} bytes, every SHA-256 as in the paper, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
