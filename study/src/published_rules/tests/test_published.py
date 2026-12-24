"""Facts published by another study: place in the history, keys, and the stored decisions."""
import datetime as dt

from memeval.bench import Bench, EvalSet
from memeval.embed import Cached, HashEmbedder
from memeval.extract import load_prompts
from memeval.datasets import longmemeval
from memeval.methods import Shared, build
from memeval.methods.updates import ingest_many
from memeval.published_facts import PublishedFacts, PublishedTypes, as_published

REC = [{"question_id": "q1", "question_type": "knowledge-update", "question": "Where do I live?", "question_date": "2023/06/01 (Thu) 10:00", "answer": "Denver", "haystack_session_ids": ["b", "a"],
        "haystack_dates": ["2023/05/20 (Sat) 09:00", "2023/05/01 (Mon) 09:00"],          # the file is not in time order
        "haystack_sessions": [[{"role": "user", "content": "I moved, I live in Denver now.", "has_answer": True}, {"role": "assistant", "content": "Good luck in Denver!"}],
                              [{"role": "user", "content": "My dog is called Rex."}, {"role": "user", "content": "I live in Boston.", "has_answer": True}]]}]
E = [["l1", "User has a dog called Rex", "OTHER", ["user", "pet:dog"], 1, None, 0.9, "2023-05-01", 1, 0, None, 0], ["l2", "User lives in Boston", "LOGISTICAL_CONTEXT", ["user", "current_city"], 0, None, 0.9, "2023-05-01", 1, 0, None, 0],
     ["l3", "User lives in Denver", "LOGISTICAL_CONTEXT", ["user", "current_city"], 1, "l2", 0.9, "2023-05-20", 0, 0, None, 0], ["l4", "User likes hiking", "HOBBIES_RECREATION", ["user", "pet:dog"], 1, None, 0.9, "2023-05-20", 0, 0, None, 0]]


def test_facts_stand_in_their_sessions():
    D, Q = longmemeval(REC)
    F = PublishedFacts(D, REC, {"q1": E})
    s1, s2 = D["q1"].sessions
    assert (s1.sid, s2.sid) == ("a", "b") and [f["fact"] for f in F(s1)] == ["User has a dog called Rex", "User lives in Boston"]
    assert [f["turn"] for f in F(s1)] == [0, 1] and F(s2)[0]["turn"] == 0
    assert F.count["facts whose day is not the day of the session"] == 0 and F.count["facts"] == 4
    m = build("hybrid@fact", Shared(Cached(HashEmbedder()), facts_of=F))
    m.ingest(D["q1"].sessions)
    assert {x.text: F.entry(x)["active"] for x in m.ix.items} == {r[1]: r[4] for r in E}


def test_rules_on_published_keys_and_stored_decisions():
    D, Q = longmemeval(REC)
    F = PublishedFacts(D, REC, {"q1": E})
    P = PublishedTypes(F)
    m = build({"name": "typed_fortunate", "dedup": False}, Shared(Cached(HashEmbedder()), facts_of=F, conflicts=P))
    ingest_many([m], [D["q1"].sessions], P)
    # Boston is switched off; the dog stays, because a hobby replaces only from confidence 0.95 on
    assert {x.text: x.known_to is None for x in m.items} == {r[1]: bool(r[4]) for r in E}
    B = Bench(Cached(HashEmbedder()), load_prompts(), log=lambda s: None)
    B.contexts(EvalSet("s", D, Q, [("", P, ["hybrid@fact", "keyed_supersession", "listed_graphrag"])]), None, F, None, [as_published])
    t = {k.split(" | ")[0]: c["q1"].text for k, c in B.C["s"].items()}
    assert "Boston" in t["hybrid@fact"] and "Rex" in t["hybrid@fact"]
    assert "Boston" not in t["keyed_supersession"] and "Rex" not in t["keyed_supersession"]       # the key rule closes the dog too
    assert "Boston" not in t["listed_graphrag"] and "Rex" in t["listed_graphrag"]
    k = "Fortunate Recall, its own decisions"
    assert "Boston" not in t[k] and "Rex" in t[k] and "Denver" in t[k]
    assert as_published(B.S["s"], B.R["s"])[k + ", word list"]["q1"].hidden == as_published(B.S["s"], B.R["s"])[k]["q1"].hidden


def test_without_published_facts_the_provider_adds_nothing():
    D, Q = longmemeval(REC)
    B = Bench(Cached(HashEmbedder()), load_prompts(), log=lambda s: None)
    B.contexts(EvalSet("s", D, Q, [("", None, ["hybrid"])]), None, None, None, [as_published])
    assert list(B.C["s"]) == ["hybrid | 10 memories"] and dt.datetime(2023, 5, 1, 9) == D["q1"].sessions[0].when
