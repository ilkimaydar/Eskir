"""The counts made after the runs that need no file from the web and take seconds: second counts of the parts and of the choice by a sample, and the tables and
printed numbers laid out again from the stored result files. The long programs (upg_analyses.py, ref2_counts.py) are run by hand; see the front page."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "results", "paper")


def run(name, *args):
    r = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "src", "evaluation", name), *args], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def same(folder, names):
    for name in names:
        with open(os.path.join(folder, name), "rb") as a, open(os.path.join(PAPER, name), "rb") as b:
            assert a.read().replace(b"\r\n", b"\n") == b.read().replace(b"\r\n", b"\n"), name


def test_second_count_of_the_parts():
    assert "values equal" in run("upg_second.py", PAPER)


def test_choice_by_a_sample_and_its_second_count(tmp_path):
    run("pick.py", str(tmp_path))
    assert "mean regret" in run("second_pick.py", os.path.join(PAPER, "large_rows.csv"), os.path.join(PAPER, "large.json"))


def test_tables_and_printed_numbers_come_out_again(tmp_path):
    run("later_tables.py", PAPER, str(tmp_path))
    run("later_numbers.py", PAPER, str(tmp_path))
    same(tmp_path, sorted(os.listdir(tmp_path)))
    assert len(os.listdir(tmp_path)) == 11
