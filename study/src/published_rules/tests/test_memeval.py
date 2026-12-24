"""Tests of the harness on the hand-made dialogue of toy.py and on small constructed cases. Run: python3 -B -m pytest -q"""
from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memeval import scoring, stats, toy                                       # noqa: E402
from memeval.answer import Ranking, build_context, flipped, messages, read_range       # noqa: E402
from memeval.datasets import longmemeval, look_back                           # noqa: E402
from memeval.conflicts import (Call, KeyedDecider, LabelDecider, ModelDecider, all_objects, first_json)  # noqa: E402
from memeval.embed import Cached, HashEmbedder                                # noqa: E402
from memeval.extract import FactStore, load_prompts                           # noqa: E402
from memeval.llm import StubEngine                                            # noqa: E402
from memeval.methods import REGISTRY, Shared, build                           # noqa: E402
from memeval.methods.updates import listed_slot                              # noqa: E402
from memeval.run import Runner                                                # noqa: E402
from memeval.schema import (Evidence, Memory, Question, Session, Turn, check, question_from_json,        # noqa: E402
                            question_to_json)
from memeval.scoring import first_ranks                                       # noqa: E402
from memeval.text import count_tokens, segments                               # noqa: E402
from memeval.window import rule_window                                        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = toy.dialogue()
Q = {q.qid: q for q in toy.questions()}
P = load_prompts()
HOME = "In which city do I live?"


def day(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%d")


def shared(decider=None) -> Shared:
    fs = FactStore(P)
    for s in D.sessions:
        fs.put(s, toy.FACTS[s.sid])
    return Shared(Cached(HashEmbedder()), facts_of=fs, conflicts=decider or KeyedDecider(), window_of=rule_window,
                  llm_range_of=lambda q, t: None, prompts=P)


def store(spec, upto=None, decider=None):
    m = build(spec, shared(decider))
    m.ingest(D.upto(None if upto is None else day(upto)))
    return m


def cities(mem: list[Memory]) -> list[str]:
    """Home cities named by the returned memories, in rank order."""
    return [c for m in mem for c in ("Boston", "Denver", "Austin") if f"live in {c}" in m.text or f"lives in {c}" in m.text]


# ------------------------------------------------------------------------------------------- data and basic parts
def test_toy_data_is_consistent():
    n = check({"toy": D}, Q.values())
    assert n["questions"] == 8 and n["with_superseded"] == 5 and n["with_future"] == 3


def _lme_file(tmp_path, dates, qid="f9e8c073", asked="2024/01/01 (Mon) 10:00"):
    """A file in the LongMemEval format with the two evidence sessions of one labelled question."""
    lab = json.load(open(os.path.join(ROOT, "labels", "lme_ku_versions.json")))["labels"][qid]
    ss, ids = [], []
    for side in ("older", "newer"):
        n = max(lab[side]["turns"]) + 1
        ss.append([{"role": "user", "content": f"turn {j} says {lab[side]['values'][0]}" if j in lab[side]["turns"] else f"turn {j}",
                    "has_answer": j in lab[side]["turns"]} for j in range(n)])
        ids.append(lab[side]["session"])
    p = tmp_path / "lme.json"
    p.write_text(json.dumps([{"question_id": qid, "question_type": "knowledge-update", "question": "How many?", "answer": lab["newer"]["values"][0],
                              "question_date": asked, "haystack_dates": dates, "haystack_session_ids": ids, "haystack_sessions": ss}]))
    return str(p), lab


def test_times_come_from_the_loaded_file_not_from_the_label_file(tmp_path):
    p, lab = _lme_file(tmp_path, ["2023/12/01 (Fri) 08:00", "2023/12/11 (Mon) 08:00"])        # not the dates of the label file
    assert lab["older"]["date"][:7] != "2023/12"
    ds, qs = longmemeval(p, pit=True)
    check(ds, qs)
    assert [q.qid for q in qs] == ["f9e8c073@then"] and qs[0].asked_at == dt.datetime(2023, 12, 6, 8, 0)
    ds, qs = longmemeval(p)
    check(ds, qs)
    assert len(qs[0].ids("superseded")) == 1 and qs[0].outdated_values and not qs[0].flags


def test_no_version_labels_if_the_file_has_the_newer_value_first(tmp_path):
    p, lab = _lme_file(tmp_path, ["2023/12/01 (Fri) 22:00", "2023/12/01 (Fri) 17:00"])
    ds, qs = longmemeval(p)
    check(ds, qs)
    assert qs[0].flags == ("version_order",) and not qs[0].ids("superseded") and not qs[0].outdated_values
    assert longmemeval(p, pit=True)[1] == []


def test_check_refuses_misplaced_evidence():
    q = next(q for q in Q.values() if q.ids("current") and q.ids("superseded"))
    early = dataclasses.replace(q, evidence=(Evidence(q.ids("current")[0], "future"),))
    with pytest.raises(ValueError, match="before the question"):
        check({D.did: D}, [early])
    swapped = dataclasses.replace(q, evidence=(Evidence(q.ids("superseded")[0]), Evidence(q.ids("current")[0], "superseded")))
    with pytest.raises(ValueError, match="later than the current"):
        check({D.did: D}, [swapped])
    assert check({D.did: D}, [swapped], lists=True)["superseded_last"] == 1
    assert check({D.did: D}, [q])["superseded_last"] == 0


def test_a_memory_that_states_both_values_is_counted_apart():
    q = next(q for q in Q.values() if q.ids("current") and q.ids("superseded"))
    ev = {"current": ({"t2"}, ("Oslo",)), "superseded": ({"t2", "t1"}, ("Rome",)), "future": (set(), ()), "other": (set(), ())}
    both = Memory("a", "I left Rome for Oslo", dt.datetime(2023, 1, 1), tids=("t2",))
    old = Memory("b", "I live in Rome", dt.datetime(2022, 1, 1), tids=("t1",))
    f = scoring.context_flags(q, build_context([both], 100, 3), ev)
    assert f["one_holds_both"] and f["has_current"] and f["has_superseded"]
    assert not scoring.context_flags(q, build_context([old], 100, 3), ev)["one_holds_both"]


def test_first_ranks():
    a, b = Memory("a", "I live in Rome", dt.datetime(2023, 1, 1), tids=("t1",)), Memory("b", "I live in Oslo", dt.datetime(2023, 2, 1), tids=("t2",))
    ev = {"current": ({"t2"}, ("Oslo",)), "superseded": ({"t1"}, ("Rome",)), "future": (set(), ()), "other": ({"t9"}, ())}
    assert first_ranks([a, b], ev) == {"current": 2, "superseded": 1, "future": 0, "other": 0}


def test_question_round_trip():
    for q in Q.values():
        assert question_from_json(json.loads(json.dumps(question_to_json(q)))) == q


def test_segments_keep_all_words_and_the_limit():
    t = "One two three four. " * 30 + "x" * 300 + " end."
    p = segments(t, 40)
    assert " ".join(p).split() == t.split()
    assert all(count_tokens(x) <= 40 or " " not in x for x in p)


def test_registry_names_the_published_rules():
    for n in ("recency_langchain", "recency_genagents", "mem0_2026", "overwrite_mem0", "invalidate_graphiti",
              "keyed_supersession", "window_model", "forget_memorybank", "graph_hipporag2"):
        assert REGISTRY[n].rule.startswith("re-implementation of the rule published in"), n
        assert REGISTRY[n].source


# ------------------------------------------------------------------------------------------- behaviour of the methods
def test_dense_and_hybrid_return_all_versions():
    for spec in ("dense@fact", "hybrid@fact", "mem0_2026"):
        got = cities(store(spec).retrieve(HOME, day("2024-11-01"), 5))
        assert set(got) == {"Boston", "Denver", "Austin"}, spec


def test_bm25_needs_a_shared_word():
    r = store("bm25").retrieve("sourdough starter", day("2024-11-01"), 5)
    assert r and all("sourdough" in m.text or "starter" in m.text.lower() for m in r)
    assert store("bm25").retrieve("zeppelin", day("2024-11-01"), 5) == []


def test_known_filter_hides_later_statements():
    t = day("2024-04-01")
    assert "Austin" in cities(store("dense@fact").retrieve(HOME, t, 5))
    got = store("dense@fact+known").retrieve(HOME, t, 5)
    assert got and all(m.said_at <= t for m in got)


def test_langchain_recency_formula():
    m = store("recency_langchain")
    t = day("2024-10-13")
    r = m.retrieve("What does my sister Mia work as?", t, 3)
    s = m.sim("What does my sister Mia work as?")
    i = next(i for i, x in enumerate(m.ix.items) if x.tids == ("s7#0",))
    h = (t - D.sessions[-1].when).total_seconds() / 3600
    assert r[0].tids == ("s7#0",) and abs(r[0].score - (0.99 ** h + s[i])) < 1e-5


def test_generative_agents_scales_both_terms():
    r = store("recency_genagents").retrieve("bread", day("2024-11-01"), 22)
    assert all(0.0 <= m.score <= 2.0 for m in r) and len(r) == 14


def test_window_from_the_question():
    assert rule_window("What did I bake in May 2024?", day("2024-11-01")) == (day("2024-05-01"), day("2024-06-01"))
    r = store("window_rules").retrieve("What did I do in May 2024?", day("2024-11-01"), 5)
    assert {m.tids[0][:2] for m in r} == {"s4"}
    assert rule_window(HOME, day("2024-11-01")) is None


def test_model_window_moves_but_does_not_remove():
    sh = shared()
    sh.llm_range_of = lambda q, t: (day("2024-05-19"), day("2024-05-21"))
    m = build("window_model", sh)
    m.ingest(D.sessions)
    r = m.retrieve("personal best time in the charity 5K", day("2024-11-01"), 14)
    first = [x.tids[0][:2] for x in r]
    assert first[0] == "s4" and "s5" in first and first.index("s5") > first.index("s4")
    assert read_range('```json\n{"start": "2024/05/19", "end": "2024/05/21"}\n```', day("2024-11-01")) == \
        (day("2024-05-19"), day("2024-05-21"))
    assert read_range("N/A", day("2024-11-01")) is None


def test_overwrite_forgets_the_past():
    now = store("overwrite_mem0")
    assert cities(now.retrieve(HOME, day("2024-11-01"), 10)) == ["Austin"]
    assert cities(now.retrieve(HOME, day("2024-04-01"), 10)) == ["Austin"]           # the asked time does not help
    assert cities(store("overwrite_mem0", "2024-04-01").retrieve(HOME, day("2024-04-01"), 10)) == ["Denver"]
    assert now.log["UPDATE"] == 4 and now.log["ADD"] == 4


def test_overwrite_applies_model_operations():
    def script(m):
        u = m[-1]["content"]
        if "new retrieved facts" not in u:
            return None
        if "Denver" in u.split("```")[-2]:
            return '```json\n{"memory": [{"id": "0", "text": "The user moved from Boston to Denver", "event": "UPDATE", ' \
                   '"old_memory": "x"}, {"id": "1", "text": "gone", "event": "DELETE"}, {"id": "9", "text": "bad id", ' \
                   '"event": "UPDATE"},]}\n```'
        facts = eval(u.split("```")[-2].strip())                             # a list of strings written by us
        return json.dumps({"memory": [{"id": str(10 + i), "text": f, "event": "ADD"} for i, f in enumerate(facts)]})
    m = store("overwrite_mem0", "2024-03-06", ModelDecider(StubEngine(script=script), P))
    texts = [x.text for x, a in zip(m.items, m.alive) if a]
    assert "The user moved from Boston to Denver" in texts and m.log == {"ADD": 3, "UPDATE": 1, "DELETE": 1, "CLOSE": 0,
                                                                         "DUPLICATE": 0}
    moved = next(x for x in m.items if "moved" in x.text)
    assert moved.tids == ("s3#0",) and moved.said_at == D.sessions[2].when


def test_graphiti_closes_and_keeps_edges():
    m = store("invalidate_graphiti")
    v = {x.fact["value"]: x for x in m.items if x.fact["attribute"] == "home city"}
    assert (v["Boston"].valid_to, v["Boston"].known_to) == (day("2024-03-01"), D.sessions[2].when)
    assert v["Denver"].valid_to == day("2024-08-15") and v["Austin"].valid_to is None
    r = m.retrieve(HOME, day("2024-11-01"), 10)                               # default search shows closed edges
    assert set(cities(r)) == {"Boston", "Denver", "Austin"}
    ctx = build_context(r, 600, 10)
    assert "valid from 2024-03-01 to 2024-08-15" in ctx.text and "to present" in ctx.text


@pytest.mark.parametrize("at,valid,bitemporal", [("2024-02-01", ["Boston"], ["Boston"]), ("2024-04-01", ["Denver"], ["Denver"]),
                                                 ("2024-08-20", ["Austin"], ["Denver"]), ("2024-11-01", ["Austin"], ["Austin"])])
def test_graphiti_date_filters(at, valid, bitemporal):
    """On 20 August the move of 15 August was not known yet: only the bitemporal reading gives the belief of that day."""
    f = lambda a: cities(store({"name": "invalidate_graphiti", "asof": a}).retrieve(HOME, day(at), 10))   # noqa: E731
    assert f("valid") == valid and f("bitemporal") == bitemporal
    k = store({"name": "keyed_supersession", "asof": True}).retrieve(HOME, day(at), 10)
    assert cities(k) == bitemporal


def _flip() -> list[Session]:
    return [Session(f"f{i}", day(d), (Turn(f"f{i}#0", "user", f"I live in {c}."),)) for i, (d, c) in
            enumerate([("2024-01-01", "Boston"), ("2024-02-01", "Denver"), ("2024-03-01", "Boston")])]


@pytest.mark.parametrize("spec,expected", [("overwrite_mem0", ["Boston"]), ("keyed_supersession", ["Boston"]), ("listed_graphrag", ["Boston"]),
                                           ({"name": "invalidate_graphiti", "asof": "bitemporal"}, ["Denver"])])
def test_value_that_returns(spec, expected):
    """A -> B -> A. In Graphiti's rule the third statement is a duplicate of the closed first edge; that edge is kept
    closed and the edge of B stays open, so the store still believes B. The two other rules follow the return."""
    fs = FactStore(P)
    for s in _flip():
        c = s.turns[0].text[10:-1]
        fs.put(s, [{"subject": "user", "attribute": "home city", "value": c, "fact": f"The user lives in {c}.",
                    "valid_from": None, "valid_to": None, "turn": 0}])
    sh = shared()
    sh.facts_of = fs
    m = build(spec, sh)
    m.ingest(_flip())
    assert cities(m.retrieve(HOME, day("2024-04-01"), 10)) == expected


def test_keyed_store_returns_only_open_rows():
    m = store("keyed_supersession")
    assert cities(m.retrieve(HOME, day("2024-04-01"), 10)) == ["Austin"]
    assert m.log["CLOSE"] == 4


def test_print_order_and_dates_change_the_text_only():
    r = _runner()
    c = r.retrieve(["hybrid", {"name": "hybrid", "order": "newest first", "label": "back"}, {"name": "hybrid", "render": "undated", "label": "bare"}])
    q = next(q for q in r.Q if q.qid == "home-now")
    a, b, u = (c[k][q.qid] for k in ("hybrid", "back", "bare"))
    assert [m.mid for m in b.used] == [m.mid for m in a.used][::-1] and b.text.split("\n") == a.text.split("\n")[::-1]
    assert [m.mid for m in u.used] == [m.mid for m in a.used] and "[2024" not in u.text and "[2024" in a.text
    says = lambda x: messages(q, x, P)[0]["content"]                                             # noqa: E731
    assert "the newest first" in says(b) and "the newest first" not in says(a) + says(u)
    assert "starts with the date" not in says(u) and "starts with the date" in says(a) and "starts with the date" in says(b)
    t = r.retrieve([{"name": "hybrid", "say": "answer_rule_note", "label": "told"}])["told"][q.qid]
    assert t.text == a.text and says(t).replace(P["answer_rule_note"].strip() + "\n", "") == says(a) != says(t)


def test_published_list_closes_only_its_own_relations():
    """Home and occupation are on the list, a personal best is not: both times stay open."""
    m = store("listed_graphrag")
    assert m.log["CLOSE"] == 3 and cities(m.retrieve(HOME, day("2024-11-01"), 10)) == ["Austin"]
    r = " ".join(x.text for x in m.retrieve("What is my personal best time in the charity 5K?", day("2024-11-01"), 10))
    assert "27:12" in r and "25:50" in r
    slot = lambda a: listed_slot(Memory("m", "", day("2024-01-01"), fact={"subject": "User", "attribute": a, "value": "x"}))  # noqa: E731
    assert slot("current job title") == slot("occupation") == ("user", "role")
    assert slot("favorite tea") != slot("favorite color") and slot("number of cities visited") is None is slot("")


def _typist(category="LOGISTICAL_CONTEXT", sure=0.9, kind="OTHER", retract=()):
    """A model that gives the facts of a session their category and slot as Fortunate Recall asks for them."""
    def model(m):
        if m[0]["role"] == "system":
            return json.dumps({"category": kind})
        rows = []
        for l in m[-1]["content"].split("FACTS:\n")[1].splitlines():                            # noqa: E741
            n, t = l.split(". ", 1)
            slot = ["user", "current_city"] if "lives in" in t else ["mia", "job"] if "Mia" in t else None
            rows.append({"n": int(n), "category": category, "slot_key": slot, "event_time": None, "is_retracted": t.split()[-1] in retract, "confidence": sure, "has_numeric_value": False})
        return "Here you are: " + json.dumps(rows)
    return StubEngine(script=model)


@pytest.mark.parametrize("category,sure,closed", [("LOGISTICAL_CONTEXT", 0.9, 3), ("LOGISTICAL_CONTEXT", 0.7, 0), ("IDENTITY_SELF_CONCEPT", 0.9, 0), ("IDENTITY_SELF_CONCEPT", 0.96, 3)])
def test_typed_store_replaces_by_category_and_confidence(category, sure, closed):
    e = _typist(category, sure)
    sh = shared(ModelDecider(e, P))
    m = build("typed_fortunate", sh)
    m.ingest(D.sessions)
    assert m.log["CLOSE"] == closed and sh.conflicts.bad == 0
    now = cities(m.retrieve_with(HOME, day("2024-11-01"), 10, ['{"category": "OTHER"}']))
    assert now == ["Austin"]                                   # without a closing, the newest fact of a slot still wins when asked
    past = "In which city did I live before Austin?"
    assert cities(m.retrieve_with(past, day("2024-11-01"), 10, [""])) == (["Austin"] if closed else ["Austin", "Boston", "Denver"])
    w = build({"name": "typed_fortunate", "router": "words"}, sh)
    w.ingest(D.sessions)
    assert cities(w.retrieve_with(past, day("2024-11-01"), 10, [""])) == ["Austin", "Boston", "Denver"]      # the word "before" opens replaced facts


def test_typed_store_in_the_grid_and_with_the_key_rule():
    e = _typist()
    r = _runner(filter_engine=e, decider=ModelDecider(e, P))
    c = r.retrieve(["typed_fortunate", {"name": "typed_fortunate", "router": "words", "label": "typed, words"}])
    assert cities(c["typed_fortunate"]["home-now"].used) == ["Austin"] and r.decider.by_kind["type"] and r.asked["typed_fortunate"]["prompts"] == len(Q)
    k = store("typed_fortunate")                               # no model: every fact is OTHER, its key is its slot
    assert k.log["CLOSE"] == 4 and cities(k.retrieve(HOME, day("2024-11-01"), 10)) == ["Austin"]


def test_label_decider_needs_no_keys():
    pairs = {("s3#0", "s1#0"), ("s6#0", "s3#0")}
    sh = shared(LabelDecider(pairs))
    for s in D.sessions:                                                      # remove what the keyed rule would use
        sh.facts_of.put(s, [dict(f, attribute="") for f in toy.FACTS[s.sid]])
    m = build({"name": "invalidate_graphiti", "asof": "bitemporal"}, sh)
    m.ingest(D.sessions)
    assert cities(m.retrieve(HOME, day("2024-11-01"), 10)) == ["Austin"]


def test_memorybank_forgets_old_memories():
    m = store("forget_memorybank")
    assert m.retrieve(HOME, day("2025-11-01"), 10) == []


def test_hipporag_ranks_the_passage_of_the_fact():
    r = store("graph_hipporag2").retrieve("What does my sister Mia work as?", day("2024-11-01"), 3)
    assert {x.tids[0] for x in r} & {"s1#0", "s7#0"}


def test_oracle_and_controls():
    sh = shared()
    m = build("oracle", sh)
    m.ingest(D.sessions)
    for q in Q.values():
        sh.question = q
        assert {t for x in m.retrieve(q.text, q.asked_at, 9) for t in x.tids} == set(q.ids("current"))
    assert store("none").retrieve(HOME, day("2024-11-01"), 5) == []
    assert [x.tids[0] for x in store("last_k").retrieve(HOME, day("2024-11-01"), 2)] == ["s7#1", "s7#0"]


def test_hiding_never_pushes_out_another_memory():
    """The greedy filling skips what does not fit. After hiding, a long memory must not take the room of one that the
    unfiltered context showed (example of the proof reader: lengths 72, 182, 162, budget 234)."""
    import random
    from memeval.text import count_tokens
    from memeval.answer import line

    def mem(i, n):
        return Memory(f"m{i:02d}", " ".join(["word"] * n), day("2024-01-01") + dt.timedelta(days=i), "user", (f"t{i}",))
    a, b, c = mem(0, 66), mem(1, 176), mem(2, 156)
    size = [count_tokens(line(m)) + 1 for m in (a, b, c)]
    budget = size[0] + size[2]
    assert size[1] <= budget < size[0] + size[1]
    assert [m.mid for m in build_context([a, b, c], budget, 10).used] == ["m00", "m02"]
    assert [m.mid for m in build_context([b, c], budget, 10).used] == ["m01"]                    # the needed m02 is gone
    assert [m.mid for m in build_context(Ranking([a, b, c], {0}), budget, 10).used] == ["m02"]   # it stays
    rnd = random.Random(5)
    for _ in range(300):
        ms = [mem(i, rnd.randint(1, 60)) for i in range(rnd.randint(1, 14))]
        hid, k, bud = {i for i in range(len(ms)) if rnd.random() < .3}, rnd.randint(1, 8), rnd.randint(20, 400)
        base, x = build_context(ms, bud, k), build_context(Ranking(ms, hid), bud, k)
        gone = {ms[i].mid for i in hid}
        assert {m.mid for m in base.used} - gone <= {m.mid for m in x.used} and not gone & {m.mid for m in x.used}
        assert len(x.used) <= k and x.tokens == sum(count_tokens(line(m)) + 1 for m in x.used) <= bud
        assert build_context(Ranking(ms), bud, k).text == base.text
        assert [m.mid for m in Ranking(ms, hid).visible()] == [m.mid for m in ms if m.mid not in gone]


def test_controlled_contexts_differ_only_in_the_outdated_statement():
    r = Runner({"toy": D}, [Q["home-now"]], Cached(HashEmbedder()), P, k=9, budget=600, log=lambda s: None)
    a, b = ({"name": "controlled", "show": s, "pad": 3, "label": n} for s, n in ((("current",), "a"),
                                                                                (("current", "superseded"), "b")))
    c = r.retrieve([a, b, "hybrid_label_filter", "hybrid"])
    la, lb = (set(c[x]["home-now"].text.splitlines()) for x in "ab")
    assert la < lb and any("Boston" in x for x in lb - la) and any("Austin" in x for x in la)
    f = scoring.context_flags(Q["home-now"], c["hybrid_label_filter"]["home-now"], r.ev["home-now"])
    assert f["has_current"] and not f["has_superseded"]
    assert scoring.context_flags(Q["home-now"], c["hybrid"]["home-now"], r.ev["home-now"])["has_superseded"]


def test_method_that_asks_a_model_at_question_time():
    """A plug-in with ask / retrieve_with: here the 'model' names the lines to hide."""
    from memeval.methods import Method, register

    if "test_plugin" not in REGISTRY:
        @register("test_plugin")
        class Plug(Method):
            asks = True

            def ask(self, question, asked_at):
                self.r = self.hybrid(question, None)
                return [[{"role": "user", "content": f"outdated? {self.ix.items[i].text}"}] for i, _ in self.r]

            def retrieve_with(self, question, asked_at, k, outs):
                r = self.hybrid(question, None)
                assert len(outs) == len(r)
                return self.out([x for x, o in zip(r, outs) if o != "yes"], k)
    e = StubEngine(script=lambda m: "yes" if "Boston" in m[-1]["content"] or "Denver" in m[-1]["content"] else "no")
    r = Runner({"toy": D}, list(Q.values()), Cached(HashEmbedder()), P, k=9, budget=600, filter_engine=e, log=lambda s: None)
    c = r.retrieve(["test_plugin"])["test_plugin"]
    assert "Austin" in c["home-now"].text and "Boston" not in c["home-now"].text and len(c) == len(Q)
    assert r.asked["test_plugin"]["questions"] == len(Q) and r.asked["test_plugin"]["prompts"] > len(Q)


def _runner(**kw):
    fs = FactStore(P)
    for x in D.sessions:
        fs.put(x, toy.FACTS[x.sid])
    return Runner({"toy": D}, list(Q.values()), Cached(HashEmbedder()), P, k=9, budget=600, facts=fs, log=lambda s: None, **kw)


def test_newest_extracted_keeps_the_newest_match():
    """The 'model' lists every message that names a home city; code takes the largest time stamp."""
    seen = []

    def model(m):
        u = m[-1]["content"]
        seen.append(u)
        pool = u.split("Messages:\n", 1)[1].split("\n\nReturn ONLY", 1)[0]
        c = [{"serial": int(x.split(". ", 1)[0]), "fact_text": x.split(". ", 1)[1], "answer_entity": "?"}
             for x in pool.splitlines() if "I live in" in x]
        return "Here it is:\n```json\n" + json.dumps({"candidates": c}) + "\n```"
    r = _runner(filter_engine=StubEngine(script=model))
    now = r.retrieve(["newest_extracted"])["newest_extracted"]
    assert cities(now["home-now"].used) == ["Austin"] and cities(now["home-apr"].used) == ["Denver"]
    assert now["home-now"].used[0].tids == ("s6#0",) and now["piano"].used == []
    assert "Question: " + HOME in seen[0] and "<<" not in seen[0]
    full = r.retrieve(["newest_extracted", "newest_extracted+known"], "replay")         # a store that has seen everything
    assert cities(full["newest_extracted"]["home-apr"].used) == ["Austin"]                # the published rule has no asked time
    assert cities(full["newest_extracted+known"]["home-apr"].used) == ["Denver"]


def test_newest_extracted_reads_broken_output():
    m = build("newest_extracted", shared())
    m.ingest(D.sessions)
    t = int(m.ix.said[0])
    cut = '{"candidates": [{"serial": %d, "fact_text": "I live in Boston", "answer_entity": "Boston"}, {"serial": 17' % t
    assert [x.text for x in m.retrieve_with(HOME, day("2024-11-01"), 9, [cut])] == ["I live in Boston"]
    assert m.retrieve_with(HOME, day("2024-11-01"), 9, ["no list at all"]) == []
    odd = '{"candidates": [{"serial": "soon", "fact_text": "x"}, {"serial": %d, "fact_text": "I live in Boston"}]}' % t
    assert m.retrieve_with(HOME, day("2024-11-01"), 9, [odd])[0].text == "I live in Boston"


def test_convmemory_moves_demoted_memories_behind():
    calls = []

    def scorer(pairs):
        calls.append(pairs)
        return [0.9 if "Boston" in p["target"]["text"] and "Denver" in p["source"]["text"] else 0.1 for p in pairs]
    sh = dataclasses.replace(shared(), pair_scorer=scorer)
    m = build({"name": "validity_convmemory", "first": 14}, sh)
    m.ingest(D.sessions)
    got = m.retrieve(HOME, day("2024-11-01"), 99)
    plain = build("hybrid", sh)
    plain.ingest(D.sessions)
    ref = plain.retrieve(HOME, day("2024-11-01"), 99)
    assert sorted(x.mid for x in got) == sorted(x.mid for x in ref)                       # nothing is removed
    n, boston = len(ref), {i for i, x in enumerate(ref) if "Boston" in x.text}
    assert min(boston) < n - len(boston) and {i for i, x in enumerate(got) if "Boston" in x.text} == set(range(n - len(boston), n))
    assert [x.mid for x in got[:n - len(boston)]] == [x.mid for i, x in enumerate(ref) if i not in boston]
    assert len(calls[0]) == min(n, 14) * (min(n, 14) - 1) and {"query", "target", "source"} == set(calls[0][0]) and calls[0][0]["query"] == HOME
    late = build({"name": "validity_convmemory", "first": 14, "later_only": True}, sh)
    late.ingest(D.sessions)
    late.retrieve(HOME, day("2024-11-01"), 99)
    assert 0 < len(calls[-1]) < len(calls[0]) / 2 + 1


@pytest.mark.parametrize("answer,expected", [("CURRENT_STATE", ["Austin"]), ("HISTORICAL", ["Austin", "Boston", "Denver"])])
def test_memfsm_closes_pairs_and_routes_questions(answer, expected):
    def model(m):
        u = m[-1]["content"]
        if u.startswith("Do these two facts"):
            return "YES" if u.count("lives in") == 2 else "NO"
        return "YEARS" if u.startswith("Estimate") else answer
    e = StubEngine(script=model)
    r = _runner(filter_engine=e, decider=ModelDecider(e, P))
    c = r.retrieve([{"name": "lifecycle_memfsm", "near": 0.0}])
    c = next(iter(c.values()))
    assert sorted(set(cities(c["home-now"].used))) == expected
    assert r.decider.by_kind["life"] and r.decider.by_kind["pair"] and r.decider.bad == 0
    n = next(iter(r.updates.values()))
    assert n["CLOSE"] > 0 and n["calls"] == sum(r.decider.by_kind.values()) and n["words"] == sum(r.decider.words.values()) > 0


def test_memfsm_with_a_limit_compares_the_nearest_facts_only():
    def count(**kw):
        e = StubEngine(script=lambda m: "NO")
        r = _runner(filter_engine=e, decider=ModelDecider(e, P))
        r.retrieve([{"name": "lifecycle_memfsm", "near": 0.0, "expiry": False, **kw}])
        return r.decider.by_kind["pair"]
    assert 0 < count(most=1) < count(most=3) < count() == count(most=99)


def test_memfsm_key_words_and_weight_of_age():
    m = build({"name": "lifecycle_memfsm", "near": 0.0}, shared())
    m.ingest(D.sessions)
    assert m.ask("Where did I live before switching jobs?", day("2024-11-01")) == [] and len(m.ask(HOME, day("2024-11-01"))) == 1
    assert cities(m.retrieve(HOME, day("2024-11-01"), 9)) == ["Austin"]
    old = {x.text: x.score for x in m.retrieve("sourdough bread", day("2024-11-01"), 9)}
    for x in m.items:
        x.fact["_days"] = "1"
    new = {x.text: x.score for x in m.retrieve("sourdough bread", day("2024-11-01"), 9)}
    k = next(t for t in old if "sourdough" in t)
    assert new[k] == pytest.approx(old[k] / (1 + 0.3 * (164 - 1)), rel=1e-3)               # 164 full days, half-life 1 day
    past = build({"name": "lifecycle_memfsm", "near": 0.0, "asof": True}, shared())
    past.ingest(D.sessions)
    assert cities(past.retrieve(HOME, day("2024-04-01"), 9)) == ["Denver"]                 # later closings undone


def test_key_expansion_searches_facts_and_shows_turns():
    m = build("keys_longmemeval", shared())
    m.ingest(D.sessions)
    i = next(i for i, x in enumerate(m.ix.items) if x.tids == ("s6#0",))
    assert m.ix.keys[i].startswith("The user lives in Austin since 2024-08-15. By the way") and m.ix.items[i].text.startswith("By the way")
    r = _runner()
    c = r.retrieve(["keys_longmemeval", "hybrid"])
    assert "2024-08-15" not in c["keys_longmemeval"]["home-now"].text and "Austin" in c["keys_longmemeval"]["home-now"].text


def test_incremental_ingest_equals_one_ingest():
    for spec in ("hybrid@fact", "overwrite_mem0", "invalidate_graphiti", "keyed_supersession", "lifecycle_memfsm"):
        a, b = store(spec), build(spec, shared())
        for s in D.sessions:
            b.ingest([s])
        f = lambda m: [(x.text, x.valid_to) for x in m.retrieve(HOME, day("2024-11-01"), 9)]     # noqa: E731
        assert f(a) == f(b), spec


def test_sessions_must_be_in_order():
    for spec in ("dense", "overwrite_mem0"):
        with pytest.raises(ValueError):
            build(spec, shared()).ingest(D.sessions[::-1])


# --------------------------------------------------------------------------------------------- prompts and contexts
def test_context_budget_order_and_dates():
    r = store("dense").retrieve("personal best", day("2024-11-01"), 14)
    c = build_context(r, 60, 10)
    assert c.tokens <= 60 and [m.said_at for m in c.used] == sorted(m.said_at for m in c.used)
    assert all(ln.startswith("[2024-") for ln in c.text.splitlines())
    assert len(build_context(r, 10_000, 3).used) == 3


def test_prompts_have_no_open_fields():
    c = build_context(store("invalidate_graphiti").retrieve(HOME, day("2024-11-01"), 3), 300, 3)
    for style in ("answer_short", "answer_longmemeval_direct", "answer_longmemeval_steps"):
        u = messages(Q["home-now"], c, P, style)[0]["content"]
        assert "<<" not in u and "{}" not in u and HOME in u and "2024-11-01" in u
    assert "it still holds" in messages(Q["home-now"], c, P)[0]["content"]
    assert "As of 2024-11-01:" in messages(Q["home-now"], c, P, as_of=True)[0]["content"]


def test_json_reading():
    assert first_json('Sure!\n```json\n{"a": [1, 2,],}\n``` bye') == {"a": [1, 2]}
    assert first_json('[{"fact": "a } b"}] tail') == [{"fact": "a } b"}]
    assert first_json("nothing") is None
    assert all_objects('[{"x": 1}, {"y": 2}, {"z": ') == [{"x": 1}, {"y": 2}]


def test_fact_store_parses_and_limits():
    fs = FactStore(P, max_facts=2)
    out = '[{"subject":"user","attribute":"home city","value":"Rome","fact":"The user lives in Rome.","turn":0},' \
          '{"fact":"The user lives in Rome.","turn":7},{"fact":"The user has a cat.","turn":"x"},{"fact":"cut'
    f = fs.parse(out, 2)
    assert [x["fact"] for x in f] == ["The user lives in Rome.", "The user has a cat."] and f[1]["turn"] is None


def test_edge_answers_ignore_bad_numbers():
    d = ModelDecider(StubEngine(script=lambda m: '{"duplicate_facts": [0, 5], "contradicted_facts": ["1", -2, 99]}'), P)
    m = [Memory(str(i), "x", day("2024-01-01")) for i in range(3)]
    a = d.answer([Call("edge", [m[0]], m[1:], 1)])[0]
    assert (a.duplicates, a.contradicted) == ([0], [1])


# ------------------------------------------------------------------------------------------------------- scoring
@pytest.mark.parametrize("response,value,expected", [
    ("Your personal best is 25 minutes and 50 seconds.", "25:50", True), ("It was 27:12.", "25:50", False),
    ("You tried four Korean restaurants", "4", True), ("You tried three different ones", "four", False),
    ("You were pre-approved for $400,000.", "$400,000", True), ("400k dollars", "$400,000", True),
    ("At 6 pm", "6:00 pm", True), ("You go at 7:00 pm", "6:00 pm", False), ("6:00", "6:00 pm", True),
    ("On May 7th, 2023", "7 May 2023", True), ("2023-05-07", "7 May 2023", True), ("May 8, 2023", "7 May 2023", False),
    ("May 7", "7 May 2023", True), ("in your bedroom", "in my bedroom", True), ("one hundred and twenty", "120", True),
    ("every two weeks", "every week", False), ("three times a week", "3 times per week", True),
    ("for 3 months", "a month", False), ("We've met up twice.", "2 times", True), ("Yes, you do.", "Yes.", True),
    ("No, she uses paper.", "Yes.", False), ("a 5K run in May", "5000", False), ("I caught 7 on May 8", "7", True),
    ("on May 7", "7", False), ("Premier Gold", "Premier Silver", False), ("1.3k followers", "1300", True)])
def test_value_matching(response, value, expected):
    assert scoring.contains(response, value) is expected


def _ctx(q: Question, spec="hybrid@fact", upto=None):
    r = Runner({"toy": D}, list(Q.values()), Cached(HashEmbedder()), P, k=4, budget=400, facts=shared().facts_of,
               log=lambda s: None)
    return r, r.retrieve([spec], "live")[spec if isinstance(spec, str) else "x"][q.qid]


def test_error_classes_come_from_labels():
    q = Q["home-now"]
    r, c = _ctx(q)
    cl = lambda a, ok=False: scoring.classify(q, a, ok, c, r.ev[q.qid])[0]                       # noqa: E731
    assert cl("Austin", True) == "correct" and cl("You live in Denver.") == "outdated fact"
    assert cl("You live in Chicago.") == "model error"                        # the evidence was in the context
    e = build_context([], 100, 3)
    assert scoring.classify(q, "Chicago", False, e, r.ev[q.qid])[0] == "not retrieved"
    assert scoring.classify(q, "Denver", False, e, r.ev[q.qid])[0] == "outdated fact"
    q = Q["home-apr"]
    assert scoring.classify(q, "Austin", False, e, r.ev[q.qid])[0] == "future fact"
    assert scoring.classify(Q["piano"], "Mia", False, e, r.ev["piano"])[0] == "should have abstained"
    o = Question("o", "toy", "o", "adversarial", "x?", q.asked_at, "none", answerable=False, other_values=("self-care",))
    assert scoring.classify(o, "Self-care is important", False, e)[0] == "wrong person"


def test_a_fact_on_another_matter_from_the_same_turn_is_no_evidence():
    """s1#0 states Boston and Mia's job: Mia's fact must not count as an outdated home city."""
    r, _ = _ctx(Q["home-now"])
    mia = Memory("m", "The user's sister Mia works as a nurse.", day("2024-01-10"), tids=("s1#0",), fact={"value": "nurse"})
    f = scoring.context_flags(Q["home-now"], build_context([mia], 100, 3), r.ev["home-now"])
    assert not f["has_superseded"]
    assert scoring.context_flags(Q["mia-now"], build_context([mia], 100, 3), r.ev["mia-now"])["superseded_only"]


def test_whole_pipeline_live_and_replay():
    r = Runner({"toy": D}, list(Q.values()), Cached(HashEmbedder()), P, k=3, budget=400, facts=shared().facts_of,
               range_engine=StubEngine(), log=lambda s: None)
    bt = {"name": "invalidate_graphiti", "asof": "bitemporal", "label": "graphiti at t"}
    specs = ["dense@fact", "overwrite_mem0", bt, "oracle", "none"]
    acc = {}
    for prot in ("live", "replay"):
        rows = r.answer(r.retrieve(specs, prot), StubEngine(), judge=StubEngine(), as_of=prot == "replay")
        assert len(rows) == len(specs) * len(Q)
        for m in {x["method"] for x in rows}:
            acc[(prot, m)] = sum(x["judge"] for x in rows if x["method"] == m)
        if prot == "replay":
            bad = {x["qid"]: x["class"] for x in rows if x["method"] == "overwrite_mem0" and not x["judge"]}
            assert {bad[i] for i in ("home-feb", "home-apr", "home-aug")} == {"future fact"}
    assert acc[("live", "oracle")] == acc[("replay", "oracle")] == 8
    assert acc[("replay", "graphiti at t")] > acc[("replay", "overwrite_mem0")]


def test_published_judge_prompt_is_used():
    u = scoring.judge_messages(Q["home-now"], "Austin", P)[0]["content"]
    assert "updated answer is the required answer" in u and u.endswith("Answer yes or no only.")
    assert "unanswerable question" in scoring.judge_messages(Q["piano"], "I don't know.", P)[0]["content"]
    assert scoring.read_verdict("Yes.") and not scoring.read_verdict("No")
    assert scoring.read_verdict("analysis yes it seems ... assistantfinalno", True) is False
    assert scoring.read_verdict("analysis yes it seems", True) is None


def test_print_format_is_separate_from_the_rule():
    """Twins of a row hold the same memories; only the printed dates differ."""
    r = Runner({"toy": D}, [Q["home-now"]], Cached(HashEmbedder()), P, k=9, budget=600, facts=shared().facts_of,
               log=lambda s: None)
    g = {"name": "invalidate_graphiti", "label": "g"}
    c = r.retrieve([g, {**g, "render": "said", "label": "g, dates only"}, "hybrid@fact",
                    {"name": "hybrid", "unit": "fact", "render": "interval", "label": "hybrid, open intervals"}])
    a, b, h, i = (c[k]["home-now"] for k in ("g", "g, dates only", "hybrid@fact", "hybrid, open intervals"))
    assert [m.mid for m in a.used] == [m.mid for m in b.used] and "valid from" in a.text and "valid from" not in b.text
    assert [m.mid for m in h.used] == [m.mid for m in i.used] and i.text.count("to present") == len(i.used)
    assert a.text.count("to present") < len(a.used)


def test_cache_can_be_carried_over(tmp_path):
    e = StubEngine(str(tmp_path / "c.jsonl"))
    ms = [[{"role": "user", "content": f"Memories:\n[x] number {i} apple\n\nCurrent date: d\nQuestion: apple {i}\n"}] for i in range(50)]
    out, seen = e.chat(ms), set()
    p = e.export(seen, limit=900)
    assert len(p) > 1 and all(len(x) <= 900 for x in p) and e.export(seen) == []
    f = StubEngine()
    assert f.load(p) == 50 and f.chat(ms) == out and f.stat["cached"] == 50


def test_audit_files(tmp_path):
    rows = [{"qid": f"q{i}", "question": "x", "asked_at": "2024-01-01", "gold": "g", "response": f"r{i}", "method": "m",
             "model": "s", "judge": i % 3 == 0, "match": i % 2 == 0} for i in range(300)]
    a, k = str(tmp_path / "a.csv"), str(tmp_path / "k.csv")
    assert scoring.audit_sample(rows, a, k, 100) == 100
    t = list(csv.reader(open(a)))
    key = {r["item"]: r["judge"] for r in csv.DictReader(open(k))}
    assert "judge" not in t[0]
    with open(a, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(t[0])
        for r in t[1:]:
            w.writerow(r[:5] + ["yes" if key[r[0]] == "1" else "no", ""])
    g = scoring.agreement(a, k)
    assert g["n"] == 100 and g["agreement"] == 1.0 and abs(g["kappa"] - 1) < 1e-12


# ----------------------------------------------------------------------------------------------------- statistics
def test_statistics():
    rng = np.random.default_rng(1)
    a = rng.random(400) < 0.7
    b = np.where(rng.random(400) < 0.85, a, ~a)
    cl = [i // 40 for i in range(400)]
    m = stats.mcnemar(a, b)
    from scipy.stats import binomtest
    assert abs(m["p"] - binomtest(min(m["a_only"], m["b_only"]), m["a_only"] + m["b_only"]).pvalue) < 1e-9
    s = stats.paired_bootstrap(a, a, cl)
    assert s["diff"] == 0 and s["p"] == 1.0
    up = stats.paired_bootstrap(np.ones(400), np.zeros(400), cl)
    assert up["lo"] == up["hi"] == 1.0 and up["p"] < 0.001
    f = stats.signflip([1.0] * 10, [0.0] * 10, range(10))
    assert abs(f["p"] - 2 / 1024) < 1e-12
    assert stats.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])
    lo, hi = stats.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3


def test_bootstrap_interval_covers():
    """The 95 percent interval of a clustered difference holds the true value in about 95 of 100 repetitions."""
    rng = np.random.default_rng(7)
    hit = 0
    for _ in range(100):
        eff = np.repeat(rng.normal(0.1, 0.1, 40), 10)
        x = eff + rng.normal(0, 0.3, 400)
        r = stats.paired_bootstrap(x, np.zeros(400), np.repeat(np.arange(40), 10), 1000)
        hit += r["lo"] <= 0.1 <= r["hi"]
    assert hit >= 86


# ------------------------------------------------------------------------------------ one call for the whole list
def test_list_filter_hides_what_the_model_names_and_nothing_else():
    m = store("list_filter")
    t = day("2024-11-01")
    p = m.ask(HOME, t)
    assert len(p) == 1 and len(p[0]) == 1
    u = p[0][0]["content"]
    lines = [x for x in u.splitlines() if x[:1].isdigit()]
    assert len(lines) == min(20, len(m.ix.items)) and "<<" not in u and "asked on 2024-11-01" in u
    dates = [x.split("[", 1)[1][:10] for x in lines]
    assert dates == sorted(dates)                                                     # oldest first
    plain = m.retrieve_with(HOME, t, 100, ["none"])
    assert not plain.hidden and len(plain) == len(m.hybrid(HOME, None))
    for bad in ("None of the 20 notes.", "", "no", "99, 0"):
        assert not m.retrieve_with(HOME, t, 100, [bad]).hidden
    two = m.retrieve_with(HOME, t, 100, ["1 and 3."])
    gone = {x.text for i, x in enumerate(two) if i in two.hidden}
    assert len(two.hidden) == 2 and all(any(" ".join(g.split()) in x for x in (lines[0], lines[2])) for g in gone)
    a, b = build_context(plain, 4000, 10), build_context(two, 4000, 10)
    assert {x.text for x in a.used} - gone <= {x.text for x in b.used} and not gone & {x.text for x in b.used}


def test_list_filter_in_the_runner_with_the_stub():
    r = Runner({D.did: D}, list(Q.values()), Cached(HashEmbedder()), load_prompts(), filter_engine=StubEngine(), log=lambda s: None)
    seen = {}
    c = r.retrieve(["hybrid", "list_filter"], ranked_to=lambda m, q, x: seen.setdefault((m, q.qid), x))
    assert r.asked["list_filter"]["prompts"] == len(Q) and set(c["list_filter"]) == set(Q)
    assert all(not hasattr(x, "hidden") for x in seen.values())
    assert any(c["list_filter"][q].text != c["hybrid"][q].text for q in Q)


def test_pair_pruning_drops_the_earlier_note_of_a_named_pair():
    m = build({"name": "prune_pmem", "near": -1.0}, shared(None))
    m.ingest(D.sessions)
    t = day("2024-11-01")
    s, r, pairs = m._pairs(HOME, t)
    p = m.ask(HOME, t)
    assert len(p) == len(pairs) > 0 and all("<<" not in x[0]["content"] for x in p)
    it = m.ix.items
    assert all(it[a].said_at.date() < it[b].said_at.date() for a, b in pairs) and len({i for x in pairs for i in x}) <= 12
    out = m.retrieve_with(HOME, t, 100, ["Yes."] + ["no"] * (len(p) - 1))
    assert {out[i].mid for i in out.hidden} == {it[pairs[0][0]].mid}
    assert not m.retrieve_with(HOME, t, 100, ["No, yes"] * len(p)).hidden
    n = build({"name": "prune_pmem", "near": 2.0}, shared(None))
    n.ingest(D.sessions)
    assert n.ask(HOME, t) == [] and not n.retrieve_with(HOME, t, 100, []).hidden


# ------------------------------------------------------------------------------------ questions that look back
def test_look_back_moves_the_clock_and_keeps_the_time_asked_about():
    then = [q for q in Q.values() if q.ids("future")]
    back = look_back({D.did: D}, then)
    check({D.did: D}, back)
    for a, b in zip(then, back):
        assert b.at == a.asked_at and b.asked_at.date() == D.sessions[-1].when.date() and b.asked_at > a.asked_at
        assert b.text == f"As of {a.asked_at:%Y-%m-%d}: {a.text}" and (b.gold, b.evidence, b.future_values) == (a.gold, a.evidence, a.future_values)
        assert question_from_json(json.loads(json.dumps(question_to_json(b)))) == b
        u = messages(b, build_context([], 100, 3), P)[0]["content"]
        assert f"Current date: {b.asked_at:%Y-%m-%d}" in u and f"Question: As of {a.asked_at:%Y-%m-%d}: " in u
    same_day = dataclasses.replace(then[0], asked_at=next(s.when for s in D.sessions for t in s.turns if t.tid in then[0].ids("future")) - dt.timedelta(minutes=5))
    assert look_back({D.did: D}, [same_day]) == []
    with pytest.raises(ValueError, match="after it is asked"):
        check({D.did: D}, [dataclasses.replace(back[0], about=back[0].asked_at + dt.timedelta(days=1), evidence=())])


def test_a_flipped_context_is_the_context_printed_the_other_way():
    r = _runner()
    c = r.retrieve(["hybrid", {"name": "hybrid", "order": "newest first", "label": "back"}])
    for q in Q:
        a, b = c["hybrid"][q], c["back"][q]
        assert flipped(a) == b and flipped(b) == a and messages(Q[q], flipped(a), P) == messages(Q[q], b, P)


def test_answers_that_name_both_values_are_seen():
    q = Q["home-now"]
    assert scoring.match("You moved from Denver to Austin.", q) and scoring.names_other("You moved from Denver to Austin.", q)
    assert not scoring.names_other("Austin", q) and scoring.names_other("<think>Austin?</think>Denver", q)
    past = Q["home-feb"]                                                                  # the other value is the later one there
    assert scoring.names_other("Denver", past) and not scoring.names_other("Boston", past)


def test_check_knows_questions_for_the_first_value():
    q = dataclasses.replace(Q["home-now"], qid="first", evidence=(Evidence("s1#0"), Evidence("s3#0", "future"), Evidence("s6#0", "future")))
    with pytest.raises(ValueError, match="before the question"):
        check({D.did: D}, [q])
    assert check({D.did: D}, [q], earlier=True)["asks_earlier"] == 2
    with pytest.raises(ValueError, match="before the question"):                      # said before the needed statement: no later value
        check({D.did: D}, [dataclasses.replace(q, evidence=(Evidence("s6#0"), Evidence("s1#0", "future")))], earlier=True)


def test_only_date_filters_see_the_time_asked_about():
    then = next(q for q in Q.values() if q.ids("future"))
    back = look_back({D.did: D}, [then])[0]
    r = Runner({D.did: D}, [back], Cached(HashEmbedder()), P, facts=shared().facts_of, filter_engine=StubEngine(), log=lambda s: None)
    got = {}
    asof = [{"name": "invalidate_graphiti", "asof": a, "label": a} for a in ("valid", "bitemporal")] + [{"name": "keyed_supersession", "asof": True, "label": "keyed, as of"}]
    r.retrieve(["hybrid", "hybrid+known", "list_filter+known", "recency_langchain", "recency_genagents", "keyed_supersession"] + asof, ranked_to=lambda m, q, x: got.setdefault(m, x))
    late = lambda m: any(x.said_at > back.at for x in got[m])                              # noqa: E731
    assert late("hybrid") and late("recency_langchain") and late("recency_genagents")       # the store has seen everything
    assert not late("hybrid+known") and not late("list_filter+known") and not late("bitemporal") and not late("keyed, as of")
    # the ages of the recency rules are counted from the moment of asking: the same scores as for a question about today
    now = dataclasses.replace(back, about=None, evidence=(), qid="x")
    r2 = Runner({D.did: D}, [now], Cached(HashEmbedder()), P, log=lambda s: None)
    r2.retrieve(["recency_langchain", "recency_genagents"], ranked_to=lambda m, q, x: got.setdefault(m + "2", x))
    for m in ("recency_langchain", "recency_genagents"):
        assert [(x.mid, x.score) for x in got[m]] == [(x.mid, x.score) for x in got[m + "2"]]
    f = scoring.context_flags(back, build_context(got["hybrid"], 4000, 20), r.ev[back.qid])
    g = scoring.context_flags(back, build_context(got["hybrid+known"], 4000, 20), r.ev[back.qid])
    assert f["has_future"] and not g["has_future"]


def test_two_dialogues_with_equal_ids_and_dates_are_kept_apart():
    """Found by the research lead: the index was cached by session ids and times only."""
    from memeval.schema import Dialogue
    t = dt.datetime(2024, 1, 1, 9)
    ds = {n: Dialogue(n, (Session("000", t, (Turn("000#0", "user", x),)),)) for n, x in (("ann", "Ann has a cat."), ("bob", "Bob has a dog."))}
    sh = Shared(Cached(HashEmbedder()))
    for n, x in (("ann", "Ann has a cat."), ("bob", "Bob has a dog.")):
        m = build("dense", sh)
        m.ingest(ds[n].sessions)
        assert [z.text for z in m.retrieve("pet?", t, 5)] == [x]
    qs = [Question(n, n, n, "x", "Which pet?", t, "x", evidence=(Evidence("000#0"),)) for n in ds]
    r = Runner(ds, qs, Cached(HashEmbedder()), P, log=lambda s: None)
    for name, by in r.retrieve(["dense", "hybrid", "newest_first"]).items():
        assert "cat" in by["ann"].text and "dog" in by["bob"].text, name
