"""The grid of the long runs with the stub model."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memeval import toy                                                      # noqa: E402
from memeval.bench import Bench, EvalSet, kind, pieces, saved_pieces, unpieces  # noqa: E402
from memeval.conflicts import KeyedDecider, ModelDecider                      # noqa: E402
from memeval.embed import Cached, HashEmbedder                                # noqa: E402
from memeval.extract import FactStore, load_prompts                           # noqa: E402
from memeval.llm import StubEngine                                            # noqa: E402

P = load_prompts()
D = {"toy": toy.dialogue()}
Q = toy.questions()


def facts():
    fs = FactStore(P)
    for s in D["toy"].sessions:
        fs.put(s, toy.FACTS[s.sid])
    return fs


def bench():
    e = StubEngine()
    b = Bench(Cached(HashEmbedder()), P, log=lambda s: None)
    turns = ["dense", "hybrid", "oracle"]
    b.contexts(EvalSet("now", D, Q, [("", KeyedDecider(), turns + ["hybrid@fact"]), ("keys", KeyedDecider(), ["overwrite_mem0", "invalidate_graphiti"]),
                                     ("model", ModelDecider(e, P), ["overwrite_mem0"])], cuts={"3 memories": (3, 600), "600 tokens": (100, 600)}),
               engine=e, facts=facts(), providers=[newest_twice])
    b.contexts(EvalSet("past", D, [q for q in Q if q.ids("future")], [("", KeyedDecider(), ["hybrid", "hybrid+known"])], protocol="replay", as_of=True, readers=("a",)))
    return b


def newest_twice(s, runner, engine, log):
    """A provider: the memories of the fused ranking, newest first."""
    from memeval.methods import build
    out = {}
    m = build("hybrid", runner.shared())
    m.ingest(s.D["toy"].sessions)
    for q in s.Q:
        r = [x for x in m.retrieve(q.text, q.asked_at, 99) if x.said_at <= q.asked_at]
        out[q.qid] = sorted(r, key=lambda x: x.said_at, reverse=True)
    return {"plug-in": out}


def test_a_reader_can_have_its_own_print_order():
    b, seen = bench(), {"old": [], "new": []}
    for key, first in (("old", False), ("new", True)):
        e = StubEngine(script=lambda m, k=key: seen[k].append(m[0]["content"]) or "Austin")
        b.read(key, e, only=["now"], newest_first=first)
    assert not any("the newest first" in x for x in seen["old"]) and all("the newest first" in x for x in seen["new"])
    day = lambda x: [l[1:11] for l in x.split("Memories:")[1].split("Current date")[0].splitlines() if l.startswith("[2")]      # noqa: E731, E741
    assert all(day(x) == sorted(day(x)) for x in seen["old"]) and all(day(x) == sorted(day(x), reverse=True) for x in seen["new"]) and any(len(day(x)) > 1 for x in seen["new"])
    n = {k: len([x for x in b.rows if x["reader"] == k]) for k in seen}
    assert n["old"] == n["new"] > 0 and b.newest_first == {"new"}


def test_grid_from_contexts_to_tables():
    b = bench()
    assert set(b.C["now"]) == {f"{m} | {c}" for m in ("dense", "hybrid", "oracle", "hybrid@fact", "overwrite_mem0 [keys]", "invalidate_graphiti [keys]",
                                                     "overwrite_mem0 [model]", "plug-in") for c in ("3 memories", "600 tokens")}
    assert all(len(c.used) <= 3 for m, by in b.C["now"].items() if m.endswith("3 memories") for c in by.values())
    e1, e2 = StubEngine(), StubEngine(script=lambda m: "I don't know.")
    e2.name = "silent"
    b.read("a", e1)
    b.read("b", e2)
    assert {(x["set"], x["reader"]) for x in b.rows} == {("now", "a"), ("past", "a"), ("now", "b")}        # set "past" is only for reader a
    n = len(b.rows)
    assert n == 16 * len(Q) * 2 + 2 * 3
    e1.close()
    b.judge(StubEngine())
    assert len(b.rows) == n and all(x["judged_by"] == "stub" for x in b.rows)
    t, c = b.report(n_boot=200)
    o = next(x for x in t if (x["set"], x["reader"], x["cut"], x["method"]) == ("now", "a", "3 memories", "oracle"))
    assert o["accuracy"][0] > 0.8 and o["by_kind"]["changed"][1] == 5 and o["shown"]["has_superseded"] == [0, 5]
    s = next(x for x in t if (x["set"], x["reader"], x["cut"], x["method"]) == ("now", "b", "3 memories", "oracle"))
    assert s["by_kind"]["none"] == [1, 1] and s["by_kind"]["changed"][0] == 0
    fam = [x for x in c if (x["set"], x["reader"], x["cut"], x["kind"], x["reference"]) == ("now", "a", "3 memories", "changed", "hybrid")]
    assert len(fam) == 7 and all(x["p_holm"] >= x["p"] for x in fam)
    assert any(x["reference"] == "hybrid@fact" for x in c)
    assert {x["what"].split()[0] for x in b.cost} == {"contexts", "provider", "answers", "judge"}


def test_pack_holds_every_row_and_flag():
    b = bench()
    b.read("a", StubEngine())
    o = unpieces(pieces(b.pack(), limit=1000))
    assert len(o["rows"]) == len(b.rows)
    x, r = b.rows[7], o["rows"][7]
    assert (o["sets"][r[0]], o["readers"][r[1]], o["methods"][r[2]], o["questions"][x["set"]][r[3]], o["answers"][r[4]]) == \
        (x["set"], x["reader"], x["method"], x["qid"], x["response"])
    f = o["context_flags_hex"]["now"]["oracle | 3 memories"]
    i = o["questions"]["now"].index("home-now")
    assert int(f[2 * i:2 * i + 2], 16) & 1 and not int(f[2 * i:2 * i + 2], 16) & 4
    k = o["ranks_hex"]["now"]["hybrid"]
    assert len(k) == 8 * len(Q) and int(k[8 * i:8 * i + 2], 16) > 0


def test_provider_must_rank_every_question():
    def lazy(s, runner, engine, log):
        return {"half": {s.Q[0].qid: []}}
    b = Bench(Cached(HashEmbedder()), P, log=lambda s: None)
    with pytest.raises(ValueError, match="no ranking"):
        b.contexts(EvalSet("now", D, Q, [("", KeyedDecider(), ["dense"])]), providers=[lazy])


def test_too_little_time_skips_a_set():
    b = bench()
    b.minutes = 0.0
    e = StubEngine()
    e.stat.update(tok_in=100, seconds=10.0)                                                # a very slow model
    b.read("a", e)
    assert b.rows == [] and len(b.skipped) == 2


def test_kinds_of_questions():
    k = {q.qid: kind(q) for q in Q}
    assert k["home-now"] == "changed" and k["home-feb"] == "between" and k["piano"] == "none" and k["bread"] == "other"


def test_value_match_comes_first_and_the_judge_second():
    import dataclasses
    b = Bench(Cached(HashEmbedder()), P, log=lambda s: None)
    q2 = [dataclasses.replace(q, gold_aliases=(q.gold,)) if kind(q) == "changed" else q for q in Q]             # labels with a value
    b.contexts(EvalSet("now", D, q2, [("", KeyedDecider(), ["hybrid"])]))
    b.read("a", StubEngine(script=lambda m: "Something else."))
    j = StubEngine(script=lambda m: "yes")
    j.name = "kind judge"
    b.judge(j)
    by = {q.qid: q for q in q2}
    assert all(x["judge"] for x in b.rows)
    for x in b.rows:
        q = by[x["qid"]]
        assert x["right"] == (not (q.answerable and q.gold_aliases)) and (x["class"] == "correct") == x["right"]
    assert {x["right"] for x in b.rows} == {True, False}
    o = b.pack()
    i = o["row_fields"].index("right")
    assert sum(r[i] for r in o["rows"]) == sum(x["right"] for x in b.rows)


def test_questions_that_look_back_are_a_kind_of_their_own():
    from memeval.datasets import look_back
    b = Bench(Cached(HashEmbedder()), P, log=lambda s: None)
    back = look_back(D, [q for q in Q if q.ids("future")])
    b.contexts(EvalSet("back", D, back, [("", KeyedDecider(), ["hybrid", "hybrid+known", "oracle"])]))
    b.read("a", StubEngine())
    t, c = b.report(n_boot=50, n_flip=50)
    assert {k for x in t for k in x["by_kind"]} == {"past"} and any(x["kind"] == "past" for x in c)
    assert b.pack()["kinds"]["back"] == ["past"] * len(back)


def test_pieces_are_found_in_an_executed_notebook(tmp_path):
    import json
    ps = pieces({"facts": ["a" * 50, "b"]}, limit=40)
    assert len(ps) > 1
    out = [{"outputs": [{"text": [f"noise\n===PIECE facts {i}/{len(ps)}\n", p + "\n===END\n"]}]} for i, p in enumerate(ps, 1)]
    out += [{"outputs": [{"text": ["===PIECE broken 1/2\nabc\n===END\n"]}]}, {"source": "no outputs"}]
    p = tmp_path / "run.ipynb"
    p.write_text(json.dumps({"cells": out}))
    assert saved_pieces(str(p)) == {"facts": {"facts": ["a" * 50, "b"]}}


JUNK = ["", " ", "None", "no", "Yes", "yes, 3", "```json\n{", "[]", "{}", "null", "[1, 2, 3]", '{"memory": 5}', '{"memory": [{"id": "x", "event": "UPDATE"}, 7]}',
        '{"memory": [{"id": "0", "text": null, "event": "UPDATE", "old_memory": "a"}, {"id": 99, "event": "DELETE"}]}', '{"duplicate_facts": "a", "contradicted_facts": [99, "x", -1]}',
        '{"duplicate_facts": [0], "contradicted_facts": [0, 0]}', '{"candidates": [{"serial": "x"}, 3]}', '{"candidates": {"serial": 1}}', '{"candidates": [{"serial": 1e40, "fact_text": 5}]}',
        '{"start": "2023/02/31", "end": 5}', '{"start": "2023/02/01", "end": "2022/01/01"}', "HISTORICAL", "YEARS", "<think> 1, 2", "99999999999999999999999", "\u0000\ud7ff \u2028 {\"a\": [}",
        '[{"fact": "x"}, {"fact": 3, "turn": "z", "value": {"a": 1}}, "y", {"fact": "I moved", "turn": 0, "subject": null, "attribute": ["b"], "value": 7, "valid_from": "soon"}]']


@pytest.mark.parametrize("seed", range(4))
def test_nonsense_from_the_model_never_stops_a_run(seed):
    import hashlib
    from memeval.methods import REGISTRY

    def junk(m):
        return JUNK[int.from_bytes(hashlib.sha256(f"{seed}{m[-1]['content']}".encode()).digest()[:4], "little") % len(JUNK)]
    e = StubEngine(script=junk)
    fs = FactStore(P, max_facts=8)
    fs.fill(e, D["toy"].sessions, max_new=50, log=lambda s: None)
    b = Bench(Cached(HashEmbedder()), P, log=lambda s: None)
    skip = {"controlled"}
    names = [n for n in REGISTRY if n not in skip]
    from memeval.methods.updates import Updating
    up = [n for n in names if issubclass(REGISTRY[n], Updating)]
    scorer = lambda pairs: [0.4] * len(pairs)                                             # noqa: E731
    b.contexts(EvalSet("now", D, Q, [("", KeyedDecider(), [n for n in names if n not in up]), ("model", ModelDecider(e, P), up)]), engine=e, facts=fs, scorer=scorer)
    b.contexts(EvalSet("past", D, [q for q in Q if q.ids("future")], [("model", ModelDecider(e, P), up)], protocol="replay", as_of=True), engine=e, facts=fs, scorer=scorer)
    b.read("a", e)
    b.judge(e)
    t, c = b.report(n_boot=50, n_flip=50)
    assert len(t) == sum(len(x) for x in b.C.values()) and c
    unpieces(pieces(b.pack()))
