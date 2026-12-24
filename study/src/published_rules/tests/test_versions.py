"""Notes from versions of a text: passages, ends, returns, and questions about an earlier version."""
import datetime as dt
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memeval import versions as V                                  # noqa: E402
from memeval.answer import build_context, messages                  # noqa: E402
from memeval.embed import Cached, HashEmbedder                       # noqa: E402
from memeval.extract import load_prompts                             # noqa: E402
from memeval.run import Runner                                       # noqa: E402
from memeval.schema import check                                     # noqa: E402
from memeval.scoring import context_flags                            # noqa: E402
from memeval.text import count_tokens                                # noqa: E402

A = "Whale\n\nThe whale lives in the sea and eats krill every day.\n\nThe total population is estimated to be 5,000 animals."
B = A.replace("5,000", "7-8,000")
C = B.replace("eats krill", "EATS POO")
TEXTS = [A, B, C, B, B.replace("7-8,000", "10,000")]
WHEN = [f"2005-02-2{i}T10:0{i}:00" for i in range(5)]


def bundle(dom="wiki_revisions"):
    d = {"did": dom + "/Right whale", "sessions": [{"sid": f"{i:03d}", "when": WHEN[i], "turns": [{"tid": f"{i:03d}#0", "speaker": "record", "text": t}]} for i, t in enumerate(TEXTS)]}
    q = lambda k, at, gold: {"qid": f"q{k}", "did": d["did"], "at": at, "steps_back": 4 - at, "gold": gold, "as_of": WHEN[at], "flags": [], "evidence": [[f"{at:03d}#0", "current"]],       # noqa: E731
                             "dated_text": f"What is the total population as of {WHEN[at].replace('T', ' ')} UTC?"}
    return d, [q(1, 1, "7-8,000"), q(2, 0, "5,000"), q(3, 4, "10,000"), q(4, 2, "42")]


def test_the_log_rebuilds_every_version():
    rnd = random.Random(3)
    base = [[f"line {i} of block {b} says {rnd.randint(0, 99)}" for i in range(rnd.randint(1, 5))] for b in range(6)]
    texts = []
    for _ in range(25):
        b = rnd.randrange(len(base))
        if rnd.random() < .2 and texts:
            texts.append(rnd.choice(texts))                        # somebody restores an old version
            continue
        base[b] = [x if rnd.random() < .6 else f"changed {rnd.randint(0, 9)} here in block {b}" for x in base[b]] or ["empty"]
        texts.append("\n\n".join("\n".join(x) for x in base))
    log = V.version_log(texts)
    for i, t in enumerate(texts):
        there = {n.text for n in log if n.added <= i and (n.removed is None or n.removed > i)}
        assert there == set(V.passages(t))
    assert all(n.before is None or log[n.before].removed == n.added for n in log) and any(n.returns for n in log)


def test_passages_are_short_and_complete():
    t = "a " * 700 + "\n\n== Head ==\n|x = 1\n|y = 2\n\nlast"
    p = V.passages(t)
    assert " ".join(p).split() == t.split() and all(count_tokens(x) <= 200 for x in p) and "== Head == |x = 1 |y = 2" in p


def test_questions_about_an_earlier_version():
    d, qs = bundle()
    D, Q, c = V.article(d, qs)
    assert check({D.did: D}, Q)["questions"] == 2 and c["questions"] == 3 and c["returns"] == 1             # q3 asks for the last version
    q = next(x for x in Q if x.qid == "q1")
    text = {t.tid: t.text for s in D.sessions for t in s.turns}
    assert ["7-8,000" in text[t] for t in q.ids("current")] == [True] and "5,000 animals" in text[q.ids("superseded")[0]] and "10,000" in text[q.ids("future")[0]]
    assert q.about == dt.datetime(2005, 2, 21, 10, 1) and q.asked_at > q.about
    r = Runner({D.did: D}, Q, Cached(HashEmbedder()), {}, log=lambda s: None)
    c = r.retrieve([{"name": n, "render": "minute", "label": n} for n in ("hybrid_sum", "closed_exactly", "valid_exactly")] + [{"name": "hybrid_sum", "known_filter": True, "render": "minute", "label": "cut"}])
    f = {m: context_flags(q, by[q.qid], r.ev[q.qid]) for m, by in c.items()}
    assert f["hybrid_sum"]["has_current"] and f["hybrid_sum"]["has_future"] and f["hybrid_sum"]["has_superseded"]
    assert not f["closed_exactly"]["has_current"] and f["closed_exactly"]["has_future"]
    assert f["valid_exactly"]["has_current"] and not f["valid_exactly"]["has_future"] and not f["valid_exactly"]["has_superseded"]
    assert f["cut"]["has_current"] and f["cut"]["has_superseded"] and not f["cut"]["has_future"]
    u = messages(q, c["valid_exactly"][q.qid], load_prompts())[0]["content"]
    assert "[2005-02-21 10:01] Right whale: The total population is estimated to be 7-8,000 animals." in u and "Current date: 2005-02-24" in u


def test_differences_of_commits_become_notes():
    d, qs = bundle("github_commits")
    diff = "diff --git a/Cargo.toml b/Cargo.toml\nindex 1..2\n--- a/Cargo.toml\n+++ b/Cargo.toml\n@@ -8,7 +8,7 @@\n-version = \"0.8.2\"\n+version = \"0.9.0\"\n@@ -20,2 +20,2 @@\n+other = 1\n"
    d["sessions"][1]["turns"][0]["text"] = diff
    qs = [{**qs[0], "gold": "0.9.0"}]
    D, Q, c = V.commits(d, qs)
    text = {t.tid: t.text for s in D.sessions for t in s.turns}
    assert len(Q) == 1 and [text[t] for t in Q[0].ids("current")] == ['Cargo.toml @@ -8,7 +8,7 @@ -version = "0.8.2" +version = "0.9.0"']
    check({D.did: D}, Q)
