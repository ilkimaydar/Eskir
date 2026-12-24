"""runs/published_account.py on made-up files with known losses (no file of the release is read here)."""
import gzip
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "src", "published")
sys.path[:0] = [RUNS, os.path.join(os.path.dirname(HERE), "src", "reading")]; os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:2])
import published_account as P                                              # noqa: E402


def test_answer_rule_and_patterns(tmp_path):
    assert P.verdict("Yamaha", "Yamaha Motor Racing", ["Ducati"]) == "right" and P.verdict("Yamah", "Yamaha Motor Racing", []) == "other"
    assert P.verdict("Ducati, not Yamaha Motor Racing", "Yamaha Motor Racing", ["Ducati"]) == "both" and P.verdict("Ducati.", "Yamaha", ["Ducati"]) == "outdated"
    f = tmp_path / "t.py"; f.write_text('X = {\n    "P54": {\n        "statements": ["{s} plays for {v}.",\n                       "{v} is the club {s} turns out for."],\n        "questions": ["Which team does {s} play for?"],\n')
    p = P.patterns(str(f)); assert p == {"P54": ["{s} plays for {v}.", "{v} is the club {s} turns out for."]}
    assert P.value_of("F.C. X is the club A (B) turns out for.", "A (B)", p["P54"]) == "F.C. X" and P.value_of("nothing", "A", p["P54"]) is None


def test_whole_evaluation_on_made_up_answers(tmp_path):
    """b = 0.5, right with the outdated note alone never; designs free or lose lists at random, so the account has to hold and its covariance is small."""
    rng, N, n = np.random.default_rng(1), 300, 150
    res, rel, out = tmp_path / "results", tmp_path / "release", tmp_path / "out"; res.mkdir(); rel.mkdir()
    S, Q, K, C = [], [], [], []
    for i in range(N):
        S += [{"id": f"o{i}", "year": 2010, "text": f"P{i} plays for Old{i}."}, {"id": f"c{i}", "year": 2012, "text": f"P{i} plays for New{i}."}]
        Q.append({"query_id": f"q{i}", "question": f"Which team does P{i} play for?", "relation": "P54"}); K.append({"query_id": f"q{i}", "fact_ids": [f"o{i}", f"c{i}"], "current_ids": [f"c{i}"], "gold_value": f"New{i}", "subject": f"P{i}"})
        for m in ("small", "large"):
            for name, code in P.LISTS.items():
                a = f"New{i}" if code == "c" or (code in ("co", "oc") and rng.random() < 0.5) else f"Old{i}"
                t = "\n".join(f"{j}. P{i} plays for {'New' if x == 'c' else 'Old'}{i}." for j, x in enumerate(code, 1))
                C.append({"model": m, "prompt": f"Memories:\n{t}\n\nQuestion: Which team does P{i} play for?\nAnswer using only the memories above. Reply with the answer only, no explanation.", "text": a})
    for name, rows in (("statements_anchored_test", S), ("queries_anchored_test", Q), ("key_anchored_test", K)):
        (rel / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with gzip.open(rel / "llm_cache.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in C)
    pat = tmp_path / "t.py"; pat.write_text('"P54": {\n "statements": ["{s} plays for {v}."],\n "questions": []\n')
    luck = {m: rng.random(n) < 0.5 for m in ("small", "large")}              # which questions the reader gets right with both notes in view
    def row(state):
        rec = [{"current@5_text": float(s != "lost"), "contamination@5_text": float(s == "both"), "current@1_text": float(s == "clean")} for s in state]
        return {"retrieval_records": rec, "readers": {m: {"records": [{"correct": float(s == "clean" or s == "both" and luck[m][i])} for i, s in enumerate(state)], "n_failed": 0} for m in luck}}
    draw = lambda p, q: list(rng.choice(["clean", "lost", "both"], n, p=[p, q, 1 - p - q]))                  # noqa: E731
    cell = {"cosine-rag": {"as_is": row(["both"] * n), "read_keyed_collapsed": row(["clean"] * n)}, "keep-latest-oracle": {"as_is": row(["clean"] * n)}, "fuzzy-rw-key": {"as_is": row(["clean"] * n)}, "time-rerank": {"as_is": row(["both"] * n)}}
    cell |= {f"sys{i}": {"as_is": row(draw(p, q))} for i, (p, q) in enumerate([(0.8, 0.1), (0.3, 0.05), (0.5, 0.5), (0.1, 0.8), (0.9, 0.0)])}
    (res / "stalebench_sysreader_x.json").write_text(json.dumps({"by_config": {"anchored": cell, "anchor_free": cell}}))
    x = subprocess.run([sys.executable, "-B", os.path.join(RUNS, "published_account.py"), str(res), str(rel), str(pat), str(out), "--boot", "400"], capture_output=True, text=True)
    assert x.returncode == 0, x.stderr[-2000:]
    R = json.load(open(out / "published_account.json"))
    assert R["statements whose value was not read"] == 0 and not R["made lists, no dates"]["prompts not in the cache"]
    assert all(abs(v[0] - 0.5) < 0.1 and abs(v[1] - 0.5) < 0.1 for v in R["losses (A), b and c1"].values())
    t = R["P1"]["all cells, first list"]
    assert t["(A) losses from other facts"]["holds"] and t["(B) losses from one half, score on the other"]["holds"] and t["cells"] == 6 * 2 * 2
    assert R["P1"]["order only (the account says about 0)"]["error of 'nothing changes'"] == 0
    assert R["P2"]["mean regret by the account"] < 1 and R["P3, when asked minus on arrival"]["inside 5 points"]
