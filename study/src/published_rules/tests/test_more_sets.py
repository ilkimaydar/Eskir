"""Label rules of the further sets: which turn states a published statement, and what happens if none does."""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memeval.datasets import longmemeval                       # noqa: E402
from memeval.more_sets import _located, by_answer, by_statement, rumba_located           # noqa: E402
from memeval.schema import Dialogue, Evidence, Question, Session, Turn   # noqa: E402

T0 = dt.datetime(2024, 1, 1, 9)
S = [Session("000", T0, (Turn("000#0", "user", "Hello there"), Turn("000#1", "assistant", "You live in Seattle"), Turn("000#2", "user", "I live in Seattle, near the lake"))),
     Session("001", T0 + dt.timedelta(days=9), (Turn("001#0", "user", "Bread needs flour"),)),
     Session("002", T0 + dt.timedelta(days=20), (Turn("002#0", "user", "We moved, I now live in Austin"), Turn("002#1", "user", "Seattle was home once")))]
D = {"d": Dialogue("d", tuple(S))}
Q = Question("q", "d", "d", "x", "Where do I live?", T0 + dt.timedelta(days=30), "Austin", evidence=(Evidence("002#0"), Evidence("000#2", "superseded")))


def test_the_user_turn_with_most_words_of_the_statement():
    assert by_statement(S[0], "User lives in Seattle") == "000#2"          # not the assistant's turn
    assert by_statement(S[1], "User lives in Seattle") is None
    assert by_statement(S[2], "User lives in Austin") == "002#0"
    assert by_statement(S[0], "") is None


def test_located_labels():
    q, how = _located(D, Q, [("000", "User lives in Seattle", "superseded"), ("002", "User lives in Austin", "current")])
    assert how == "located" and q.ids("current") == ("002#0",) and q.ids("superseded") == ("000#2",)
    q, how = _located(D, Q, [("000", "User lives in Seattle", "superseded"), ("002", "User keeps bees", "current")])
    assert how == "valid statement not located" and not q.evidence
    q, how = _located(D, Q, [("000", "User keeps bees", "superseded"), ("002", "User lives in Austin", "current")])
    assert how == "outdated statement not located" and q.ids("current") == ("002#0",) and not q.ids("superseded")
    q, how = _located(D, Q, [("002", "User lives in Austin now", "superseded"), ("002", "User lives in Austin", "current")])
    assert how == "one turn states both" and not q.ids("superseded")


def _record(order):
    s = {"a": [{"role": "user", "content": "The bag cost 30 dollars", "has_answer": True}], "b": [{"role": "user", "content": "The bag cost 40 dollars", "has_answer": True}],
         "c": [{"role": "user", "content": "Nothing new"}]}
    days = [f"2023/0{i + 1}/01 (Sun) 10:00" for i in range(len(order))]
    return {"question_id": "zz", "question_type": "knowledge-update", "question": "What did the bag cost?", "answer": "40 dollars", "question_date": "2023/09/01 (Fri) 10:00",
            "haystack_dates": days, "haystack_session_ids": list(order), "haystack_sessions": [s[i] for i in order]}


def test_records_and_repeated_statements(tmp_path):
    import json
    lab = tmp_path / "lab.json"
    lab.write_text(json.dumps({"labels": {"zz": {"kind": "current", "older": {"session": "a", "turns": [0], "values": ["30"]}, "newer": {"session": "b", "turns": [0], "values": ["40"]}}}}))
    _, q = longmemeval([_record("acb")], str(lab))
    assert q[0].ids("current") == ("b#0",) and q[0].ids("superseded") == ("a#0",) and not q[0].flags
    _, q = longmemeval([_record("acba")], str(lab))                          # the old statement is said again after the new one
    assert not q[0].ids("superseded") and q[0].flags == ("statement_repeated",)
    _, q = longmemeval([_record("accb")], str(lab))                          # only an unrelated session twice
    assert q[0].ids("superseded") == ("a#0",) and not q[0].flags


def test_labels_by_turn_from_labels_by_session():
    assert by_answer(S[2], "Where do I live?", "Austin") == "002#0" and by_answer(S[2], "Where do I live?", "Lima") is None
    every = tuple(Evidence(t.tid, r) for s, r in ((S[0], "superseded"), (S[2], "current")) for t in s.turns)
    q = Question("q", "d", "d", "UpdatingInfo", "In which city do I live near the lake?", T0 + dt.timedelta(days=30), "Austin", evidence=every, flags=("changed",))
    out, n = rumba_located(D, [q])
    assert out[0].ids("current") == ("002#0",) and out[0].ids("superseded") == ("000#2",) and n["valid evidence located"] == 1 and out[0].flags == ("changed",)
    out, n = rumba_located(D, [Question("q", "d", "d", "UpdatingInfo", "In which city do I live near the lake?", q.asked_at, "Lima", evidence=every)])
    assert out[0].evidence == () and n["valid evidence not located"] == 1
    gone = Question("q", "d", "d", "DeleteInfo", "Do I live near the lake?", q.asked_at, "No such information", answerable=False, evidence=tuple(e for e in every if e.role == "superseded"))
    out, n = rumba_located(D, [gone])
    assert out[0].ids("superseded") == ("000#2",) and not out[0].ids("current")


def test_deleted_facts_keep_their_kind_without_a_located_turn():
    from memeval.bench import kind
    q = Question("q", "d", "d", "DeleteInfo", "Do I live near the lake?", T0 + dt.timedelta(days=30), "none", answerable=False, flags=("deleted",))
    assert kind(q) == "deleted" and kind(Question("q", "d", "d", "Abstention", "x?", T0, "none", answerable=False)) == "none"
