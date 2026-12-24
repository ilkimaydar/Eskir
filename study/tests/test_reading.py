"""Tests of the CPU programs: facts_read.py and eval_cpu.py. Run: python3 -B -m pytest -q -p no:cacheprovider tests/test_reading.py"""
import json, os, random, subprocess, sys
import numpy as np
import pytest
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", d) for d in ("reading", "facts", "published", "evaluation")]
SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
import eval_cpu as E          # noqa: E402
import facts_read as X        # noqa: E402

K = ("Q1", "P108")
V = [dict(key=K, subject="Q1", rel="P108", v=v, a=a, z=z) for v, a, z in (("Hebrew University", "1961-01", "1977-12"), ("University of Michigan", "1965-01", "1965-12"), ("Stanford University", "1972-01", "1977-06"), ("University of British Columbia", "1978-01", "1986-06"), ("Berkeley", "1986-07", "1994-01"))]
POOL = [dict(key=(f"Q{i}", "P69"), subject=f"Q{i}", rel="P69", v=f"School {i}", a="1950-01", z="1955-01") for i in range(10, 20)]


def test_present_question_after_a_visit():
    x = X.item(V, V[0], "1968-11", "present", POOL)                     # Michigan is over, nobody said so; closing by rule leaves Michigan alone
    assert x["closed_by_rule"] == [1] and x["valid"] == ["Hebrew University"] and X.effect(x, (1,)) == "hidden" and X.effect(x, (0,)) == "freed" and X.effect(x, (0, 1)) == "same"
    assert "Current date: 1968-11" in X.prompt(x) and "Berkeley" not in X.prompt(x) and X.prompt(x).count("Sam Carter") == 4


def test_past_question_needs_the_older_note():
    x = X.item(V, V[3], "1985-03", "past", POOL)
    assert x["u"] == "1986-08" and X.question(x).startswith("As of March 1985: Which employer") and x["closed_by_rule"] == [4]
    assert X.effect(x, (4,)) == "hidden" and X.effect(x, (3,)) == "same" and X.effect(x, X.everything(x)) == "same"
    assert X.item(V, V[4], "1990-01", "past", POOL) is None             # the newest fact answers it: no past question


def test_pairs_twins_and_grades():
    x = X.item(V, V[2], "1973-05", "present", POOL)
    assert X.tests(x) == [(0, 1), (0, 2), (1, 2)] and "Which employer" in X.pair(x, 0, 2, True) and "Which employer" not in X.pair(x, 0, 2, False)
    a, b = X.prompt(x), X.prompt(x, twin=True)
    assert "[1972-01] user: Alex Morgan works for Stanford University." in a and "[1972-01] user: Alex Morgan works for University of Michigan." in b and sorted(a.split()) == sorted(b.split())
    assert "Older note (1965-01): user: Alex Morgan works for Stanford University." in X.pair(x, 1, 2, False, twin=True)
    assert X.grade(x, "She works for Stanford University.") == "right" and X.grade(x, "University of Michigan", twin=True) == "right" and X.grade(x, "University of Michigan") == "wrong"
    assert X.grade(x, "Stanford University, before that University of Michigan") == "both" and X.grade(x, "I don't know.") == "other"


def table(rng, n=60):
    T = {}
    for i in range(n):
        k = rng.choice(["now", "now", "past", "other"]); clean, both = rng.random() < .8, rng.random() < .6; T[i] = {"kind": k, "cluster": f"c{i % 20}", "cal": False, "right": {"P": float(both)}, "effect": {"P": "s"}, "list": {"P": "0"}}
        for d in ("A", "E", "B", "F", "C", "D", "L1", "L2"):
            e = {"L1": "f" if k == "now" else "s", "L2": "f" if k == "now" else "h" if k == "past" else "s"}.get(d) or rng.choice("fsh" if k == "now" else "sh")
            T[i]["effect"][d] = e; T[i]["right"][d] = float(clean if e == "f" else False if e == "h" else both); T[i]["list"][d] = "1" if e != "s" or rng.random() < .3 else "0"
    return T


def test_error_is_the_sum_of_its_parts_and_the_set_s_own_losses_leave_only_the_covariance():
    rng = random.Random(3)
    for _ in range(50):
        T = table(rng); now = [x for x in T.values() if x["kind"] == "now"]; b = np.mean([x["right"]["L1"] - x["right"]["P"] for x in now]); c1 = np.mean([x["right"]["P"] for x in now])
        c = np.mean([x["right"]["P"] - x["right"]["L2"] for x in T.values() if x["kind"] == "past"])
        for d in "AEBFCD":
            for k in ("now", "past", "other"):
                x = E.cell(T, list(T), d, k, {"b": .1, "c1": .5, "c": .3, "c0": .7}); assert x["error"] == pytest.approx(x["losses"] + x["covariance"] + x["other changes"]) and x["other changes"] == 0
                v = [y for y in T.values() if y["kind"] == k]; assert x["list changed, state not, percent"] == pytest.approx(100 * sum(y["effect"][d] == "s" and y["list"][d] == "1" for y in v) / len(v))
            x = E.cell(T, list(T), d, "now", {"b": b, "c1": c1, "c": c, "c0": 0}); assert x["losses"] == pytest.approx(0) and x["error"] == pytest.approx(x["covariance"])
            h = np.array([y["effect"][d] == "f" for y in now], float); bi = np.array([y["right"]["L1"] - y["right"]["P"] for y in now]); g = np.array([y["effect"][d] == "h" for y in now], float); pi = np.array([y["right"]["P"] for y in now])
            assert x["covariance"] == pytest.approx(100 * ((bi * h).mean() - bi.mean() * h.mean() - (pi * g).mean() + pi.mean() * g.mean()))      # Statement 1


def test_regret_of_a_known_case(tmp_path):
    """closing at once wins without past questions and loses with them; an account with the right losses switches between the two and has no regret"""
    C = {}
    for i in range(40):
        k = "now" if i < 20 else "past"; r = {"P": i % 2 if k == "now" else 1, "A": 1 if k == "now" else 0}; r.update(E=r["P"], B=r["P"], F=r["P"], C=r["P"], D=r["P"], L1=1, L2=1 if k == "now" else 0); e = {d: "s" for d in r}; e["A"] = "f" if k == "now" else "h"; e["L1"] = "f" if k == "now" else "s"; e["L2"] = "f" if k == "now" else "h"
        C[f"q{i}"] = {"kind": k, "cluster": f"q{i}", "calibration": False, "right": "".join(str(r[d]) for d in ("P", "A", "E", "B", "F", "C", "D", "L2", "L1")), "effect": "".join(e[d] for d in ("P", "A", "E", "B", "F", "C", "D", "L2", "L1")), "keys": ["0"] * 9, "router": -1, "each": {}, "needed": [], "shown": [], "rows": []}
    los = {"b": .5, "c": 1.0, "c1": .5, "c0": .5, "from": {"now": 20, "past": 20, "other": 0}}; d = tmp_path / "run"; d.mkdir()
    json.dump({"designs": ["P show all", "A", "E", "B", "F", "C", "D", "L close, by labels", "L wait, by labels"], "cases": C}, open(d / "cases.json", "w")); json.dump({"set": "toy", "lm": {"model": "m"}, "stamps": [{"losses": los}, {"losses": los}]}, open(d / "result.json", "w"))
    subprocess.run([sys.executable, "-B", SRC + "/evaluation/eval_cpu.py", str(tmp_path / "o.json"), str(d)], check=True, capture_output=True); r = json.load(open(tmp_path / "o.json")); m = r["H3, mean regret in points over runs"]
    grid = [i / 20 for i in range(21)]; best = [max(0, .5 * (1 - p) - p) for p in grid]
    assert m["chosen, own losses"] == 0 and m["P"] == pytest.approx(100 * np.mean(best), abs=.01) and m["A"] == pytest.approx(100 * np.mean([b - (.5 * (1 - p) - p) for b, p in zip(best, grid)]), abs=.01)
    assert r["H3, by run"]["toy, m"]["design chosen by share of past questions, own losses"] == "A" * 7 + "P" * 14 and r["H2, losses: own"]["mean absolute error, points"] == 0
    few = r["H3, by run"]["toy, m"]["mixes up to 30 percent past questions"]; assert few["A"][0] == 0 and few["chosen, own losses"][0] == 0 and few["P"][0] == pytest.approx(100 * np.mean(best[:7]), abs=.01)


def test_values_that_grow_with_the_calendar():
    from qtime.sets import grows_with_calendar as g
    for text, values, want in (("How old is Maria's daughter?", ["4"], True), ("What is Sam's age?", ["31"], True), ("How many years has Ann worked at Acme?", ["5"], True), ("How long has Bo played the piano?", ["two and a half years"], True),
                               ("How long have I had my cat, Luna?", ["6 months", "9 months"], True), ("How many days a week does Cy train?", ["3"], False), ("How often does she see her doctor?", ["every two weeks"], False),
                               ("How long is her commute?", ["45 minutes"], False), ("How much time do I dedicate to coding exercises each day?", ["1 hour", "2 hours"], False), ("Which language is Dee learning?", ["Spanish"], False)):
        assert g("As of 5 October 2023: " + text, values) == want, text
