"""Tests of the question-time package. Run with pytest; no model and no network needed."""
from __future__ import annotations

import datetime as dt
import math
import os
import random
import sys

import numpy as np
import pytest

sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", d) for d in ("reading", "facts", "published", "evaluation")]
from memeval import toy  # noqa: E402
from memeval.embed import Cached, HashEmbedder  # noqa: E402

from qtime import study  # noqa: E402
from qtime import items as I  # noqa: E402
from qtime.judge import FACT_KINDS, ONE_VALUE, EngineJudge, Pair, StubJudge, fact_kind_messages, kind_messages, letter, messages, over_messages  # noqa: E402
from qtime.limit import critical_score, cross_thresholds, folds, loss_allowed, threshold  # noqa: E402
from qtime.pairs import question_pairs, history_pairs, write_tests  # noqa: E402
from qtime import costs as K  # noqa: E402
from qtime.rules import differ, keeps_all, sentences, values  # noqa: E402
from qtime.waiting import Costs, Rates, against_trivial, border, bound, gain_function, gains, mix, end_adds, needs_older, question_adds, safe_to_close, value  # noqa: E402
from qtime import waiting  # noqa: E402
from qtime import experiment as X  # noqa: E402
from qtime.sets import TestSet, beam_set, longmemeval_set, memora_set, validmem_set  # noqa: E402

LOG = lambda s: None  # noqa: E731


def test_threshold_by_hand():
    z = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]          # n = 9
    assert threshold(z, 0.1) == 0.9                             # nobody may lose evidence: hide only above the largest
    assert threshold(z, 0.2) == 0.8
    assert threshold(z, 0.05) == math.inf                       # too few questions for this limit
    assert threshold([], 0.1) == math.inf
    assert threshold([-math.inf] * 50, 0.05) == -math.inf       # no needed statement is ever tested positive


@pytest.mark.parametrize("alpha,n", [(0.05, 60), (0.1, 25), (0.02, 200)])
def test_limit_holds_on_average(alpha, n):
    rng = np.random.default_rng(3)
    lost = []
    for _ in range(4000):
        x = rng.gamma(1.0, 1.0, n + 1)
        lost.append(x[-1] > threshold(list(x[:-1]), alpha))
    m = float(np.mean(lost))
    assert m <= alpha + 3 * math.sqrt(alpha / 4000)
    assert m >= alpha - 1.0 / (n + 1) - 3 * math.sqrt(alpha / 4000)     # and it is not wasteful


def test_limit_with_confidence():
    z = list(range(100, 0, -1))
    assert threshold(z, 0.05) == 96 and threshold(z, 0.05, 0.95) == 99                               # 5th largest, 2nd largest
    assert threshold(z[:58], 0.05, 0.95) == math.inf and threshold(z[:59], 0.05, 0.95) == 100        # 59 questions at least
    assert threshold(list(range(200, 0, -1)), 0.05, 0.95) == 196
    rng = np.random.default_rng(6)
    share = [float(1 - threshold(rng.random(120).tolist(), 0.1, 0.9)) for _ in range(3000)]          # uniform scores: the true share is 1 - cut
    assert np.mean(np.array(share) > 0.1) <= 0.1 + 3 * math.sqrt(0.09 / 3000)


def test_ties_never_break_the_limit():
    rng = random.Random(5)
    for _ in range(300):
        z = [float(rng.randint(0, 3)) for _ in range(20)]
        t = threshold(z, 0.2)
        assert sum(v > t for v in z) + 1 <= 0.2 * 21 + 1e-9


def test_critical_score():
    s = np.array([0.1, 0.9, 0.4, 0.7])
    assert critical_score([[1, 2]], s, [0, 1, 2, 3]) == pytest.approx(0.4)      # two places show it: the lower counts
    assert critical_score([[1], [2]], s, [1, 2]) == pytest.approx(0.9)          # both are needed: the higher counts
    assert critical_score([[1, 2]], s, [1]) == pytest.approx(0.9)               # only what is shown counts
    assert critical_score([[2]], s, [0, 1]) is None
    assert critical_score([[7]], s, [7]) == -math.inf                           # shown but never tested


def test_folds_keep_clusters_together_and_leave_the_fold_out():
    f = folds([f"d{i}" for i in range(23)])
    assert sorted(set(f.values())) == [0, 1, 2, 3, 4] and f == folds(reversed([f"d{i}" for i in range(23)]))
    z = {f"q{i}": float(i) for i in range(50)}
    g = {f"q{i}": i % 5 for i in range(50)}
    t = cross_thresholds(z, g, 0.1)
    for k in range(5):
        assert t[k] == threshold([v for q, v in z.items() if g[q] != k], 0.1)
    assert loss_allowed(0.05, 400) == pytest.approx(0.05 + 1.645 * math.sqrt(0.05 * 0.95 / 400))


def test_question_pairs_only_later_and_at_most_the_number_of_partners():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 8)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    said = np.array([5, 1, 9, 9, 3, 7, 2, 8, 4, 6, 0, 10.0])
    ps = question_pairs(X, X[0], said, depth=6, partners=3)
    assert all(said[j] > said[i] and i < 6 for i, j, _ in ps)
    assert all([k for a, _, k in ps if a == i] == list(range(1, 1 + sum(a == i for a, _, _ in ps))) for i in range(6))
    assert max(sum(i == a for a, _, _ in ps) for i in range(12)) <= 3
    assert not any(i == 11 for i, _, _ in ps)
    assert [p for p in question_pairs(X, X[0], said, 6, 9) if p[2] <= 3] == ps                       # fewer tests can be read off more


def test_write_tests_equal_a_direct_simulation():
    rng = np.random.default_rng(1)
    for n, near in ((40, 5), (700, 10)):
        X = rng.normal(size=(n, 16)).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
        said = np.sort(rng.integers(0, n // 3, n)).astype(float)
        want = np.array([0, 3, n // 2, n - 1])
        slow = {int(i): [] for i in want}
        for j in range(n):
            prev = [i for i in range(n) if said[i] < said[j]]
            for k, i in enumerate(sorted(prev, key=lambda i: -float(X[i] @ X[j]))[:near], 1):
                if i in slow:
                    slow[i].append((j, k))
        full = write_tests(X, said, want, near)
        assert full == {i: v for i, v in slow.items() if v}
        assert write_tests(X, said, want, 2) == {i: w for i, v in full.items() if (w := [x for x in v if x[1] <= 2])}
        assert history_pairs(said, near) == sum(min(near, int((said < said[j]).sum())) for j in range(n))
    with pytest.raises(ValueError):
        write_tests(X, said[::-1], want, near)


def test_values_and_question_words():
    assert values("I have 17 new ones and two old ones from Main Street.") == (frozenset({"17", "2"}), frozenset({"Main", "Street"}))
    assert differ("I now have 25 postcards.", "I have 17 postcards.") and not differ("I like tea.", "She likes tea.")
    assert keeps_all("What was my previous goal?") and keeps_all("How many hours in total?") and not keeps_all("How many bikes do I own?")
    assert sentences("One two three. By the way, I live in Rome now! Ok.") == ["One two three.", "By the way, I live in Rome now!"]


def test_prompts_differ_only_by_the_question():
    a = messages(Pair("old", "2024-01-01", "new", "2024-02-01"))[0]["content"]
    b = messages(Pair("old", "2024-01-01", "new", "2024-02-01", "Where do I live?", "2024-03-01"))[0]["content"]
    assert "Where do I live?" in b and "Question" not in a
    cut = lambda t: t.split("\nOlder note (")[1].split("\n\nIs the older note")[0]  # noqa: E731
    assert cut(a) == cut(b)
    assert b.index("not outdated if") < b.index("Where do I live?") < b.index("old\n") < b.index("): new")      # fixed text first, newer note last


def test_costs_of_a_reader_from_controlled_contexts():
    L = lambda t, n: I.Line(f"user: {t}", f"2024-01-0{n} Mon", n * 86400.0)  # noqa: E731
    its = [I.Item(f"i{k}", "LongMemEval", "Where do I live?", "2024-03-01 Fri", L("I moved to Rome.", 9), (L("I live in Oslo.", 1),), tuple(L(f"Note {j}.", 2) for j in range(5)), ("Rome",), ("Oslo",)) for k in range(40)]
    past = I.about_the_past(its)
    assert len(past) == 40 and past[0].question == "As of 6 January 1970: Where do I live?"

    class Engine:
        def chat(self, msgs, max_new=24):
            out = []
            for n, m in enumerate(msgs):
                u = m[0]["content"]
                rome, oslo = "Rome" in u, "Oslo" in u
                out.append("Oslo" if oslo and ("As of" in u or not rome or n % 4 == 0) else "Rome" if rome else "I don't know.")
            return out
    got = {}
    K.ask(Engine(), [(it, "needed", "A") for it in its] + [(it, "neither", "A") for it in its], got)
    K.ask(Engine(), [(it, "both", "A") for it in its], got)
    K.ask(Engine(), [(it, c, "A") for it in past for c in K.first_contexts(it)], got)
    k, d = K.costs(got, ["LongMemEval"], ["LongMemEval, past"])
    assert k is None                                                                                 # c1 is not known yet: no constants
    K.ask(Engine(), [(it, "outdated", "A") for it in its], got)
    k, d = K.costs(got, ["LongMemEval"], ["LongMemEval, past"])
    assert k == Costs(0.25, 1.0, 1.0, 0.75) and d["b"]["ci"][0] > 0.1 and d["largest bound"] == {"share of past questions": 0.2, "value of waiting": 0.2}
    assert K.costs(got, ["BEAM"], ["LongMemEval, past"])[0] is None


def _toy_cases():
    D = {"toy": toy.dialogue()}
    emb = Cached(HashEmbedder())
    return study.make_cases(D, toy.questions(), emb, k=12, depth=12, near=3, log=LOG), emb


def test_pipeline_on_the_toy_dialogue():
    (cases, info), emb = _toy_cases()
    by = {c.q.qid: c for c in cases}
    assert list(by) == [q.qid for q in toy.questions()] and info["questions"] == len(by)
    for m in ("ask", "arrive"):
        r = study.score_with_model(cases, StubJudge(), 12, m)
        assert r["comparisons"] > 0
    plain = {c.q.qid: study.context(c, set(), 10, 1500) for c in cases}
    c = by["home-now"]
    a = study.state(c, plain["home-now"])
    assert a == (True, True)                                               # the valid and an outdated statement are shown
    ideal = {i for g in c.groups("superseded") for i in g}
    b = study.state(c, study.context(c, ideal, 10, 1500))
    assert b == (True, False)
    m = study.measure(cases, plain, {q: study.context(by[q], {i for g in by[q].groups("superseded") for i in g}, 10, 1500) for q in by})
    assert m["loss"] == 0.0 and m["removal"] == 1.0 and m["outdated_shown"] == 0.0
    all_gone = {q: study.context(by[q], {i for g in by[q].groups() for i in g}, 10, 1500) for q in by}
    assert study.measure(cases, plain, all_gone)["loss"] == 1.0
    assert study.measure(cases, plain, plain)["changed"] == 0


def test_statements_said_after_the_asked_time_are_not_candidates():
    (cases, _), _ = _toy_cases()
    for c in cases:
        assert all(u.said_at <= c.q.asked_at for u in c.units)
    late = {c.q.qid: c.size for c in cases}
    assert late["home-feb"] < late["home-now"] and all(c.said.max() <= c.q.asked_at.timestamp() for c in cases)


def test_fewer_tests_can_be_read_off_a_run_with_more():
    D, emb, Q = {"toy": toy.dialogue()}, Cached(HashEmbedder()), toy.questions()
    many, _ = study.make_cases(D, Q, emb, k=12, depth=12, near=6, partners=6, log=LOG)
    few, _ = study.make_cases(D, Q, emb, k=12, depth=12, near=2, partners=2, log=LOG)
    for cs in (many, few):
        for m in ("ask", "arrive"):
            study.score_with_model(cs, StubJudge(), 12, m)
        study.route(cs, "arrive", {c.q.qid: not keeps_all(c.q.text) for c in cs}, "arrive+router")
    study.use_tests(many, 12, 2)
    for a, b in zip(many, few):
        assert set(a.score) == set(b.score) and all(np.array_equal(a.score[n], b.score[n]) for n in a.score)
        assert max((k for i, _, k in b.ask), default=0) <= 2 and all(k <= 2 for v in b.arrive.values() for _, _, k in v)
    before = [c.score["ask"].copy() for c in many]
    study.use_tests(many, 12)
    assert all((x.score["ask"] >= y).all() for x, y in zip(many, before))


def test_hiding_never_pushes_out_what_stays():
    (cases, _), _ = _toy_cases()
    for c in cases:
        for budget in (40, 80, 160):
            p = study.context(c, set(), 6, budget)
            for i in study.shown(c, p):
                left = {u.mid for u in p.used} - {c.units[i].mid}
                assert left <= {u.mid for u in study.context(c, {i}, 6, budget).used}


def test_labelled_only_gives_the_same_scores_for_labelled_statements():
    (full, _), emb = _toy_cases()
    D = {"toy": toy.dialogue()}
    few, _ = study.make_cases(D, toy.questions(), emb, k=12, depth=12, near=3, labelled_only=True, log=LOG)
    for cs, only in ((full, False), (few, True)):
        study.score_with_model(cs, StubJudge(), 12, "ask", labelled_only=only)
        study.score_with_model(cs, StubJudge(), 12, "arrive", labelled_only=only)
    for a, b in zip(full, few):
        for role in study.ROLES:
            for r in a.places(role):
                assert a.best("arrive", r) == b.best("arrive", r)
        for i, r in enumerate(a.rows.tolist()):
            if r in a.places(*study.ROLES):
                assert a.best("ask", i) == b.best("ask", i)
    gated = study.score_with_model(few, StubJudge(), 12, "arrive", labelled_only=True, gate=1.1)
    assert gated["comparisons"] == 0 and gated["taken as no by the gate"] > 0


class _Engine:
    name = "fake"

    def log_odds(self, msgs):
        return [1.5 if "Denver" in m[0]["content"] else -2.0 for m in msgs]


def test_engine_judge():
    assert EngineJudge(_Engine()).present(["Denver?", "x"]).tolist() == [1.5, -2.0]
    v = EngineJudge(_Engine()).score([Pair("I live in Boston", "2024-01-01", "I live in Denver", "2024-03-01"), Pair("a", "b", "c", "d")])
    assert v.tolist() == [1.5, -2.0] == EngineJudge(_Engine()).over([Pair("I live in Boston", "2024-01-01", "I live in Denver", "2024-03-01"), Pair("a", "b", "c", "d")]).tolist()


def test_router_keeps_everything_for_questions_that_look_back():
    (cases, _), _ = _toy_cases()
    info = X.test_pairs(cases, StubJudge(), 12, 3, gate=-1.0)
    assert {q for q, v in info["router"].items() if v <= 0} == {c.q.qid for c in cases if keeps_all(c.q.text)}
    for c in cases:
        for m in ("ask", "arrive"):
            a, b = c.score[m], c.score[m + "+router"]
            assert np.array_equal(a, b) if not keeps_all(c.q.text) else (b == -math.inf).all()
    assert "Question: Where do I live?" in kind_messages("Where do  I live?")[0]["content"]
    assert StubJudge().present(["Where do I live?", "Where did I live before?"]).tolist() == [2.0, -2.0]


def _count(draws, pi, lam, k, rule):
    """Expected change of accuracy per question about a changed pair, added up question by question. `draws`: equally likely
    (found, false alarm, read as now | now, read as now | past); `rule(found, read as now)` says whether a marked note is hidden."""
    g = 0.0
    for found, alarm, now_ok, past_as_now in draws:
        g += (1 - pi) * k.b * rule(found, now_ok) - pi * k.c * rule(found, past_as_now) - lam * k.c0 * rule(alarm, now_ok)
    return g / len(draws)


def test_kinds_of_facts():
    import json
    f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "facts", "kinds.json")
    if os.path.exists(f):                                                     # the copy in the code equals the list of the labels
        with open(f) as fh:
            assert [(k["letter"], k["name"], k["definition"], k["several"] == "yes") for k in json.load(fh)["kinds"]] == list(FACT_KINDS)
    assert ONE_VALUE == set("ABCDEFGH") and [letter(x) for x in ("I", "The answer is K.", "Kind C", "<think>A</think>\n\nB", "none")] == ["I", "K", "C", "B", "?"]
    t = fact_kind_messages(Pair("I work  at a bakery", "2024-01-01", "I started at a cafe", "2024-03-01"))[0]["content"]
    assert "states something else of the same kind is not enough" in over_messages(Pair("a", "1", "b", "2"))[0]["content"]
    assert "I work or study: employer" in t and "Older note (2024-01-01): I work at a bakery" in t and t.count("\n") < 25


def test_value_of_waiting():
    k = Costs(0.18, 0.53, 0.8)
    assert bound(0.0, k.b, k.c) == bound(1.0, k.b, k.c) == 0 and bound(k.b / (k.b + k.c), k.b, k.c) == pytest.approx(k.b * k.c / (k.b + k.c))
    for pi in np.linspace(0, 1, 21):
        assert value([(1.0, 0.0)], pi, 5.0, k) == pytest.approx(bound(pi, k.b, k.c))                  # a test without errors reaches the bound
        v = value([(0.5, 0.0), (0.8, 0.02), (1.0, 0.2)], pi, 2.0, k)
        assert -1e-12 <= v <= bound(pi, k.b, k.c) + 1e-12
        if pi >= border(k.b, k.c, 0.1, 0.3):                                                         # above the border: for every test
            assert value([(0.5, 0.0), (0.8, 0.02), (1.0, 0.2)], pi, 2.0, k, r1=0.1, r2=0.3) >= -1e-12
    r = gain_function([(0.5, 0.0), (0.9, 0.1)], 1.0)
    assert r(-1) == 0 and r(0.2) == pytest.approx(0.1) and r(1.0) == pytest.approx(0.8)


def test_value_with_reading_errors_against_a_count_of_every_question():
    """The best rule on arrival and the best rule with a router, both found by counting; no formula of the package is used for the truth."""
    rng = random.Random(4)
    for _ in range(300):
        n = 8
        F, L, N, P = (rng.randint(0, n) for _ in range(4))                    # of 8: pairs found, false alarms, now read as now, past read as now
        draws = [(i < F, j < L, a < N, b < P) for i in range(n) for j in range(n) for a in range(n) for b in range(n)] if rng.random() < 0.1 else None
        k, pi, lam = Costs(rng.random(), rng.random(), rng.random()), rng.random(), rng.uniform(0, 3)
        if draws is None:                                                     # the same mean without the full product, as the four are independent
            hide = lambda now, past, other: (1 - pi) * k.b * F / n * now - pi * k.c * F / n * past - lam * k.c0 * L / n * other      # noqa: E731
            early, late = max(0.0, hide(1, 1, 1)), max(0.0, hide(N / n, P / n, N / n))
        else:
            early = max(0.0, _count(draws, pi, lam, k, lambda x, now: x))
            late = max(0.0, _count(draws, pi, lam, k, lambda x, now: x and now))
        assert value([(F / n, L / n)], pi, lam, k, 1 - N / n, P / n) == pytest.approx(late - early, abs=1e-9)
    # an example of the proof check: below the border a test with false alarms can still gain by waiting
    k, pi = Costs(0.5, 0.5, 1.0), 0.2
    assert pi < border(k.b, k.c, 0.5, 0.0) and value([(1.0, 0.25)], pi, 1.0, k, r1=0.5, r2=0.0) == pytest.approx(0.075 - 0.05)


def test_kinds_and_the_break_even_share():
    assert needs_older(0.2, 0.5) == pytest.approx(0.6)
    assert safe_to_close(0.0, 0.007, 0.18, 0.53) and safe_to_close(0.0, 0.122, 0.18, 0.53) and not safe_to_close(0.0, 0.122, 0.05, 0.53) and not safe_to_close(0.2, 0.122, 0.18, 0.53)
    rng = random.Random(8)
    for _ in range(500):                                                      # by counting: a now question whose older fact still holds needs it
        pi, s, b, c = (rng.random() for _ in range(4))
        gain = (1 - pi) * (1 - s) * b - (1 - pi) * s * c - pi * c
        assert (gain > 0) == safe_to_close(pi, s, b, c)
        now = (1 - pi) * ((1 - s) * b - s * c)                                # hide on now questions only, if that pays
        assert max(gain, 0) + question_adds(pi, s, b, c) == pytest.approx(max(now, 0)) and max(now, 0) + end_adds(pi, s, b, c) == pytest.approx((1 - pi) * (1 - s) * b)


def test_the_account_and_the_trivial_predictions():
    k = Costs(0.3, 0.6, 0.8, 0.5)
    g = gains(Rates(0.8, 0.1, 0.4, 0.05), k)
    assert g == pytest.approx({"now": 0.3 * 0.8 - 0.05, "past": -0.24, "other": -0.04}) and mix(g, 0.25, 2.0) == pytest.approx(0.75 * 0.19 - 0.06 - 0.08)
    seen = [0.0, 0.10, 0.20, 0.10, 0.0]
    assert against_trivial(seen, seen)["passes"] and not against_trivial([0.0] * 5, seen)["passes"] and not against_trivial([0.03] * 5, seen)["passes"]
    assert against_trivial([0.0, 0.05, 0.15, 0.05, 0.0], seen)["ratio"] == pytest.approx(0.03 / 0.074, abs=1e-3) and not against_trivial([0.0, 0.05, 0.10, 0.05, 0.0], seen)["passes"]
    a = against_trivial([0.0, 0.08, 0.17, 0.12, 0.0], seen)
    assert a["error"] == pytest.approx(0.014) and a["error of 'nothing'"] == pytest.approx(0.08) and a["error of 'a constant'"] == pytest.approx(0.074) and a["passes"]


def test_measured_value_equals_the_formula_when_the_answers_follow_it():
    rng = np.random.default_rng(1)
    kind = {f"n{i}": "now" for i in range(3000)} | {f"p{i}": "past" for i in range(3000)} | {f"o{i}": "other" for i in range(3000)}
    b, c = 0.3, 0.6
    draw = {q: rng.random() for q in kind}                                    # one random number per question: designs are compared pairwise
    acc = {"plain": {"now": 0.5, "past": 0.9, "other": 0.9}, "close": {"now": 0.5 + b, "past": 0.9 - c, "other": 0.9}, "mark": {"now": 0.5 + b, "past": 0.9, "other": 0.9},
           "ask": {"now": 0.5 + b + 0.1, "past": 0.9, "other": 0.9}}
    right = {d: {q: draw[q] < a[kind[q]] for q in kind} for d, a in acc.items()}
    m = waiting.measured(kind, {q: q for q in kind}, right, "close", "mark", "ask", n_boot=200)
    assert m["own share"]["pi"] == 0.5 and m["lam"] == 0.5 and m["clusters"] == 9000 and 0.001 < m["noise of the curve"] < 0.02
    for r in m["curve"]:
        v, lo, hi = r["waiting"]
        assert v == pytest.approx(bound(r["pi"], b, c), abs=0.03) and lo - 1e-9 <= v <= hi + 1e-9
        assert r["seeing better"][0] == pytest.approx(0.1 * (1 - r["pi"]), abs=0.02)
        assert r["ask"][0] - max(r["close"][0], 0) == pytest.approx(r["waiting"][0] + r["seeing better"][0], abs=3e-4)      # the two parts add up
    one = waiting.measured({"a": "now"}, {"a": "a"}, {"plain": {"a": False}, "x": {"a": True}, "y": {"a": True}}, "x", "y", "y", n_boot=20)
    assert [r["pi"] for r in one["curve"]] == [0.0] and one["own share"]["waiting"][0] == 0


def test_the_same_pair_asked_for_the_past():
    D = toy.dialogue()
    q = next(x for x in toy.questions() if x.qid == "home-now")
    p = study.past_version(q, D)
    when = {t.tid: s.when for s in D.sessions for t in s.turns}
    old, new = max(when[i].date() for i in q.ids("superseded")), min(when[i].date() for i in q.ids("current"))
    day = dt.datetime.strptime(p.text.split(":")[0], "As of %d %B %Y").date()
    assert old < day < new and p.text.endswith(q.text) and study.kind_of(p) == "past" and p.asked_at == q.asked_at
    assert p.gold_aliases == (q.outdated_values[-1],) and p.future_values == (q.gold_aliases or (q.gold,)) and p.ids("superseded") == ()
    assert all(when[i].date() == old for i in p.ids("current"))
    assert study.past_version(next(x for x in toy.questions() if x.qid == "bread"), D) is None


THINGS = "bicycle guitar office garden camera kitchen laptop sofa jacket library".split()
COLOURS = "red blue green black white silver purple orange yellow brown".split()


def _little_set(persons=120):
    """Every person says two colours of one thing and other sentences. Asked now, asked for the past, asked for another fact."""
    from memeval.schema import Dialogue, Evidence, Question, Session, Turn
    D, Q = {}, []
    for p in range(persons):
        thing, a, b = THINGS[p % 10], COLOURS[p % 10], COLOURS[(p * 7 + 3) % 10 if (p * 7 + 3) % 10 != p % 10 else (p + 1) % 10]
        say = [f"The {thing} I have is {a}.", "I met Laura at the station.", "My sister visits Peru in autumn.", f"I got another {thing}, the {thing} I have is {b} now.", "The soup was too salty.", "We watch football on Sundays."]
        t0 = dt.datetime(2024, 1, 5, 10)
        D[f"d{p}"] = Dialogue(f"d{p}", tuple(Session(f"s{i}", t0 + dt.timedelta(days=20 * i), (Turn(f"s{i}#0", "user", x),)) for i, x in enumerate(say)))
        now = t0 + dt.timedelta(days=150)
        Q.append(Question(f"q{p}", f"d{p}", f"d{p}", "update", f"What colour is the {thing} I have?", now, b, (b,), True, (Evidence("s3#0"), Evidence("s0#0", "superseded")), (a,)))
        Q.append(Question(f"o{p}", f"d{p}", f"d{p}", "fact", "Which country does my sister visit in autumn?", now, "Peru", ("Peru",), True, (Evidence("s2#0"),)))
    return D, Q


class _PerfectJudge:
    name = "perfect"

    def score(self, pairs):
        w = [set(p.old.lower().split()) & set(p.new.lower().split()) & set(THINGS) for p in pairs]
        return np.array([3.0 if x and not (p.ask or "").startswith("As of") else -3.0 for p, x in zip(pairs, w)])

    def present(self, questions):
        return np.array([-3.0 if q.startswith("As of") else 3.0 for q in questions])

    def fact_kinds(self, pairs):                                              # the colour of a sofa is a property, everything else a preference
        return ["H" if "sofa" in p.old else "K" for p in pairs]

    def over(self, pairs):                                                    # only for a jacket the newer sentence states an end
        return np.array([1.0 if "jacket" in p.old else -1.0 for p in pairs])


class _Reader:
    """Follows an older colour that stands beside the newer one in half of the questions about the present; finds a past value whenever it is shown."""

    def chat(self, msgs, max_new=48):
        out = []
        for m in msgs:
            u = m[0]["content"]
            mem, ask = u.split("Memories:")[1].split("Question:")
            seen = [w.strip(".,") for ln in mem.splitlines() if " I have is " in ln for w in ln.split() if w.strip(".,") in COLOURS]
            if "country" in ask:
                out.append("Peru" if "Peru" in mem else "I don't know.")
            elif "As of" in ask:
                out.append(seen[0] if len(seen) > 1 else "I don't know.")
            else:
                misled = len(seen) > 1 and int(__import__("hashlib").sha256(u.encode()).hexdigest(), 16) % 2 == 0
                out.append(seen[0] if misled else seen[-1] if seen else "I don't know.")
        return out


def test_the_whole_experiment_on_a_little_world_where_the_truth_is_known():
    from memeval.answer import messages as ask_reader
    from memeval.extract import load_prompts
    D, Q = _little_set()
    ts = longmemeval_set(D, Q, {})
    assert ts.counts()["now"] == ts.counts()["past"] == ts.counts()["other"] == 120 and len(ts.made) == 120
    cases = X.candidates(ts, Cached(HashEmbedder()), k=6, depth=6, tests=3, log=LOG)
    info = X.test_pairs(cases, _PerfectJudge(), depth=6, tests=3, gate=-1.0)
    assert info["arrive"]["comparisons"] > 0 and info["ask"]["comparisons"] > 0
    plain = {c.q.qid: study.context(c, set(), 6, 400) for c in cases}
    pop = X.population(ts, cases, plain)
    assert len(pop) == 360
    ctx = {"plain": plain, **X.contexts(cases, X.DESIGNS, 0.0, 6, 400), **X.by_labels(ts, cases, 6, 400)}
    rt = {d: X.rates(pop, cases, by)[0] for d, by in ctx.items()}
    assert rt["plain"] == Rates(0, 0, 0, 0) and rt[X.A] == rt["L close, by labels"] == Rates(1, 0, 1, 0)
    assert rt[X.D] == rt[X.B] == rt[X.C_] == rt["L wait, by labels"] == Rates(1, 0, 0, 0)
    assert X.needed_hidden(ts, pop, cases, ctx[X.A]) == {"questions": 240, "lose a needed note": 0, "outdated notes gone": 120, "now questions": 120}
    gone = {c.q.qid: study.context(c, {i for g in c.groups() for i in g}, 6, 400) for c in cases}
    assert X.needed_hidden(ts, pop, cases, gone) == {"questions": 240, "lose a needed note": 240, "outdated notes gone": 0, "now questions": 120}
    assert X.reading_errors(pop, info["router"])[:2] == (0, 0) and X.own_share(ts, pop) == 0.0
    assert X.marks_by_kind(ts, cases, info["kinds"]["marks"]) == {"H": [0, 12], "K": [0, 96], "K+": [0, 12]} and X.safe_kinds({"K": [2, 98], "A": [4, 6], "B": [4, 5]}, 0.25) == list("BCDEFGHK") and X.safe_kinds({"A": [9, 1]}, None) == list("ABCDEFGH")
    k = info["kinds"]["kinds"]
    assert rt[X.E].p1 == rt[X.E].p3 == rt[X.F].p1 == pytest.approx(0.2) and rt[X.F].p3 == rt[X.E].p2 == rt[X.E].p4 == 0 and k["H"] == k["K+"] and k["H"] * 8 == k["K"] and info["kinds"]["calls"] == 19 * k["H"]
    right, text, other = X.answers(ts, cases, ctx, list(pop), _Reader(), load_prompts(), ask_reader)
    now = [q for q in pop if pop[q] == "now"]
    assert all(other["plain"][q] != right["plain"][q] for q in now) and not any(other[X.A][q] for q in now) and set(text) == set(ctx)       # one colour is named
    ids = {k: [q for q in pop if pop[q] == k] for k in X.KINDS}
    acc = lambda d, k: float(np.mean([right[d][q] for q in ids[k]]))  # noqa: E731
    assert acc("plain", "past") == 1 and acc(X.A, "past") == 0 and acc("plain", "other") == 1 and 0.35 < acc("plain", "now") < 0.65 and acc(X.A, "now") == 1
    k = Costs(1 - acc("plain", "now"), 1.0, 1.0)
    m = waiting.measured(pop, {c.q.qid: c.q.cluster for c in cases}, right, X.A, X.B, X.D, n_boot=100)
    p = X.predict(rt, k, m["lam"], waiting.GRID)
    r = X.compare(p, m, waiting.means(pop, right))
    assert r["error"] < 0.001 and r["passes"] and abs(r["predicted peak"][0] - k.b / (1 + k.b)) <= 0.05 and abs(r["largest excess over the bound"]) < 0.001
    assert r["measured there"][1] > 0 and r["mean error of these means"] < 0.001 and all(x["seeing better"][0] == 0 for x in m["curve"])
    c5 = X.cuts(ts, cases, plain, X.DESIGNS, info["router"], 0.05)
    lim = X.contexts(cases, X.DESIGNS, c5, 6, 400)
    assert X.rates(pop, cases, lim[X.D])[0] == Rates(1, 0, 0, 0)                      # nothing needed has a high score: the limit costs nothing
    assert X.rates(pop, cases, lim[X.A])[0].p3 <= 0.05
    part = (cases, plain, info["router"], pop)
    young, old = X.by_age(part)
    assert len(young[0]) + len(old[0]) == 360 and max(study.oldest_needed(c) for c in old[0]) < min(study.oldest_needed(c) for c in young[0])
    a, b = X.carry(part, part, X.D, 0.05, 6, 400), X.carry(young, old, X.A, 0.05, 6, 400)
    assert a["questions"] == 240 and a["loss"] <= 0.05 and a["outdated notes hidden"] == 1 and b["loss"] > 0.05             # arrival: young notes say nothing about old ones
    for d in (X.A, X.B, X.D, X.E):                                              # the loss of a cut is the one that its contexts show
        cut = float(X.carry(part, part, d, 0.05, 6, 400)["cut"])
        ctx1 = X.contexts(cases, {d: X.DESIGNS[d]}, cut, 6, 400)[d]
        use = [c for c in cases if not X.DESIGNS[d].endswith("+router") or info["router"][c.q.qid] > 0]
        assert X.carry(part, part, d, 0.05, 6, 400)["loss"] == pytest.approx(study.measure(use, plain, {c.q.qid: ctx1[c.q.qid] for c in use})["loss"], abs=1e-4)
    back = X.turned(plain)
    q0 = next(q for q in pop if pop[q] == "now")
    assert back[q0].text.split("\n") == plain[q0].text.split("\n")[::-1] and X.turned(back) == plain and "the newest first" in ask_reader(cases[0].q, back[q0], load_prompts())[0]["content"]
    assert X.better_order({"x": pop}, {"x": {"P": right["plain"], "N": right[X.B]}}, "P", "N") == {"accuracy": {"P": round((acc("plain", "now") + 1) / 2, 4), "N": 1.0}, "cells": 2, "order": "newest first"}
    assert X.better_order({"x": pop}, {"x": {"P": right["plain"], "N": right["plain"]}}, "P", "N")["order"] == "newest last" == X.better_order({}, {}, "P", "N")["order"]
    f = X.difference({"x": (list(pop), {q: q for q in pop}, right)}, X.B, X.A, n_boot=300)
    assert f["difference"] == f["sets"]["x"] == pytest.approx((acc(X.B, "past") - acc(X.A, "past")) / 3, abs=1e-3) and f["ci"][0] < f["difference"] < f["ci"][1]


def test_beam_set_and_its_scoring():
    say = lambda i, h, t: {"sid": str(i), "when": f"2024-04-01T10:{h:02d}:00", "turns": [{"tid": str(i), "speaker": "user", "text": t}]}  # noqa: E731
    d = [say(1, 0, "My Zotero library has 45 sources now, all with tags."), say(2, 5, "I pay $12.99 per month for the service."), say(3, 9, "I have 1,052 sources in my Zotero library after the import.")]
    base = {"did": "b", "cluster": "b", "answerable": True, "asked_at": "2024-04-01T23:59:59", "outdated_values": [], "flags": []}
    qs = [{**base, "qid": "b/1", "qtype": "knowledge_update", "text": "How many sources are in my Zotero library?", "gold": "1,052 sources", "evidence": [["1", "superseded"], ["3", "current"]]},
          {**base, "qid": "b/2", "qtype": "information_extraction", "text": "How much do I pay per month for the service?", "gold": "$12.99", "evidence": [["2", "current"]]},
          {**base, "qid": "b/3", "qtype": "information_extraction", "text": "Where did I meet Ana?", "gold": "in 2019", "evidence": [["2", "current"]]}]
    ts = beam_set([{"dialogues": [{"did": "b", "sessions": d}], "questions": qs}])
    assert ts.kind == {"b/1": "now", "b/2": "other"} and ts.Q[0].gold_aliases == ("1,052", "1052") and ts.Q[0].outdated_values == ("45",)
    assert ts.right(ts.Q[0], "You have 1052 sources.") and not ts.right(ts.Q[0], "45 sources") and ts.right(ts.Q[1], "$12.99")


def test_sealed_sets_are_built_from_their_form_alone():
    """Made-up records in the form of the loaders: no text of ValidMem or Memora is needed for this test."""
    s = lambda i, d, t: {"sid": i, "when": f"2024-01-{d:02d}T12:00:00", "turns": [{"tid": i, "speaker": "user", "text": t}]}  # noqa: E731
    dlg = [{"did": "c1", "sessions": [s("m1", 2, "Tom drinks oolong tea."), s("m2", 12, "Tom drinks black coffee.")]}, {"did": "c2", "sessions": [s("m3", 3, "Rita owns a parrot.")]},
           {"did": "c3", "sessions": [s("m4", 4, "The gym opens at 6 am."), s("m5", 9, "This week the gym opens at 8 am.")]}]
    q = lambda i, c, t, g, ev, **k: {"qid": i, "did": c, "cluster": c, "qtype": "A x", "text": t, "gold": g, "answerable": True, "asked_at": "2024-01-28T23:59:59", "evidence": ev, "outdated_values": [], "future_values": [],  # noqa: E731
                                     "wrong_answers": k.get("wrong", []), "lapsed_statements": k.get("lapsed", []), "later_statements": k.get("later", []), "flags": k.get("flags", [])}
    ts = validmem_set({"dialogues": dlg, "questions": [q("c1", "c1", "What does Tom drink?", "black coffee", [["m2", "current"], ["m1", "superseded"]], wrong=["oolong tea", "milk"]), q("c2", "c2", "Which pet does Rita own?", "parrot", [["m3", "current"]]),
                                                       q("c3", "c3", "When does the gym open?", "6 am", [["m4", "current"]], lapsed=["m5"], flags=["old value holds again"])]}, fill=2)
    assert ts.kind == {"c1": "now", "c1@past": "past", "c2": "other", "c3": "past"} and ts.made == {"c1@past"}
    p = next(x for x in ts.Q if x.qid == "c1@past")
    assert p.gold_aliases == ("oolong tea",) and p.text == "As of 7 January 2024: What does Tom drink?" and len(ts.D["c1"].sessions) >= 3
    g = lambda i, v, t, ev, o, f: {"qid": i, "did": "p", "cluster": "ann", "qtype": t, "text": f"What is my step goal? {i}", "gold": v, "gold_aliases": [v], "answerable": True, "asked_at": "2024-01-28T23:59:59", "evidence": ev, "outdated_values": o, "future_values": f, "flags": []}  # noqa: E731
    asof = lambda b, mode: [g("a", "8000", "as-of, current", [["m2", "current"], ["m1", "superseded"]], ["7000"], []), g("b", "7000", "as-of, past", [["m1", "current"]] + ([["m2", "future"]] if mode == "asked then" else []), [], ["8000"])]  # noqa: E731
    said = [{**x, "turns": [{**t, "speaker": "user_agent"} for t in x["turns"]]} for x in dlg[0]["sessions"]]
    ts = memora_set({"dialogues": [{"did": "p", "sessions": said}], "questions": []}, lambda b, m: [{**x, "qid": x["qid"] + ("/then" if m == "asked then" else "/back")} for x in asof(b, m)])
    assert ts.kind == {"a/then": "now", "b/then": "other", "b/back": "past"} and ts.unit == "person" and not ts.Q[1].ids("future")
    assert all(t.speaker == "user" for x in ts.D["p"].sessions for t in x.turns)


def test_kinds():
    k = {q.qid: study.kind_of(q) for q in toy.questions()}
    assert k["home-now"] == "present" and k["home-feb"] == k["home-apr"] == "past" and k["bread"] == "other" and k["piano"] == "no answer"


def test_real_facts():
    from qtime import facts as F
    say = {"P39": "Ann Lee holds the position of {}", "P54": "Bo Li plays for {}", "P6": "{} is the head of the government of Maing", "P102": "Cy Fox is a member of the {}", "P127": "gurl.com is owned by {}",
           "P35": "{} is the head of the state of Peru", "P69": "Di Ma attended {}", "P108": "Ed Oz works for {}", "P286": "{} is the head coach of FC Rom", "P488": "{} is the chair of the Club of Rome"}
    assert set(say) == set(F.RELATIONS) and all(F.value_of(r, t.format("Sir X, 1st Baron of Y")) == "Sir X, 1st Baron of Y" for r, t in say.items()) and F.value_of("P39", "nonsense") is None
    rows = [("s1", "P39", "a", "2000-01", "2004-05"), ("s1", "P39", "b", "2002-03", "2004-05"), ("s1", "P39", "a", "2004-05", "2006-01"), ("s1", "P39", "c", "2007-01", "2022-12"), ("s2", "P6", "x", "1990-01", "1995-01"), ("s2", "P6", "y", "1990-01", "1996-01"), ("s3", "P6", "z", "1990-01", "1996-01")]
    P, odd = F.fact_pairs([(s, r, say[r].format(v), b, e) for s, r, v, b, e in rows] + [("s9", "P39", "nonsense", "1", "2")])
    assert odd == 1 and [(p.old, p.new, p.truth) for p in P] == [("a", "b", "still true"), ("b", "a", "exact"), ("a", "c", "ended before")]          # facts that begin together do not close each other
    assert P[0].notes() == Pair("user: Alex Morgan holds the position of a.", "2000-01", "user: Alex Morgan holds the position of b.", "2002-03")
    assert 0.4 < np.mean([F.half(f"Q{i}") == "A" for i in range(2000)]) < 0.6
    rng = random.Random(3)
    many = [F.FactPair(f"s{i % 400}", r, f"v{i}", f"w{i}", "2000-01", "2001-01", "still true" if rng.random() < u else "exact") for i in range(3000) for r, u in [rng.choice((("P39", 0.3), ("P6", 0.05)))]]
    S, w = F.sample(many, 100, 100)
    assert len(S) < 400 and sum(w[p.pid] for p in S) == pytest.approx(3000) and abs(np.mean([p.relation == "P39" for p in S[:100]]) - np.mean([p.relation == "P39" for p in S])) < 0.05
    truth = {p.pid: (-1.0 if p.truth == "still true" else 1.0, "I" if p.relation == "P39" else "D") for p in many}
    R, one = F.rules(truth), {p.pid: 1.0 for p in many}
    n = {(r, t): sum(p.relation == r and (p.truth == "still true") == t for p in many) for r in ("P39", "P6") for t in (True, False)}
    c = {k: F.closings(many, f, one, n_boot=100) for k, f in R.items()}
    assert c["close always"]["wrong"] == pytest.approx((n["P39", True] + n["P6", True]) / 3000, abs=1e-4) and c["close always"]["kept"] == c["close always"]["closed"] == 1
    assert c["model: outdated"]["wrong"] == 0 and c["model: outdated"]["kept"] == 1
    for k in ("definition: one value at a time", "model: kind is safe"):
        assert c[k]["wrong"] == pytest.approx(n["P6", True] / (n["P6", True] + n["P6", False]), abs=1e-4) and c[k]["kept"] == pytest.approx(n["P6", False] / (n["P39", False] + n["P6", False]), abs=1e-4)
    assert abs(F.closings(S, R["close always"], w, n_boot=100)["wrong"] - c["close always"]["wrong"]) < 1e-9                                    # the weights undo the sampling
    assert F.separation(many, truth, 50)["auc"] == 1 and F.separation(many[:5], truth) is None
    assert abs(F.separation(many, {p.pid: (rng.random(), "?") for p in many}, 50)["auc"] - 0.5) < 0.05
    got = F.read(S[:20], StubJudge())
    assert set(got) == {p.pid for p in S[:20]} and all(k in "GI" for _, k in got.values()) and F.read([], StubJudge()) == {}
    more = F.read(S[:20], StubJudge(), over=True)
    assert {p: v[:2] for p, v in more.items()} == got and all(v[2] == -2.0 for v in more.values()) and len(F.rules(more)) == len(F.rules(got)) + 1
    e = F.rules({"x": (1.0, "I", 0.5), "y": (1.0, "I", -0.5), "z": (-1.0, "D", 0.5)})["model: outdated, and kind is safe or the end is stated"]
    assert [e(type("P", (), {"pid": q})) for q in "xyz"] == [True, False, False]


FACTS = """Here is a list of facts:
0. The author of Misery is Stephen King.
1. The capital of France is Paris.
2. Lionel Messi is a citizen of Argentina.
3. The headquarters of Sony is located in Tokyo.
4. The author of Misery is Richard Dawkins.
5. The official language of Peru is Spanish.
6. The chief executive officer of Apple is Tim Cook.
"""


def test_items_from_a_fact_list():
    g = {"The author of Misery is": [(0, "Stephen King"), (4, "Richard Dawkins")]}
    it, = I.from_fact_list(FACTS, ["Who is the author of Misery?", "What is the capital of France?"], [["Richard Dawkins"], ["Paris"]], g, 4)
    assert it.needed.stamp == "statement 4" and it.outdated[0].text.endswith("Stephen King.") and it.old == ("Stephen King",)
    a, b = I.lines_of(it, "needed"), I.lines_of(it, "both")
    assert len(a) == len(b) == 5 and it.outdated[0] in b and it.outdated[0] not in a and it.needed not in I.lines_of(it, "outdated") and it.needed not in I.lines_of(it, "neither")
    t = I.prompt(it, "both", "A")[0]["content"]
    assert t.index("Stephen King") < t.index("Richard Dawkins") and "higher numbers were said later" in t and "Current date" not in t
    assert "a later statement can replace" not in I.prompt(it, "both", "B")[0]["content"]
    assert I.prompt(it, "both", "B") == I.prompt(it, "both", "B")
    n = I.prompt(it, "both", "N")[0]["content"]
    assert n.index("Richard Dawkins") < n.index("Stephen King") and "the newest first" in n and sorted(n.split("Memories:")[1].splitlines()) == sorted(t.split("Memories:")[1].splitlines())
    assert I.grade(it, "The author of Misery is Richard Dawkins.") == "right" and I.grade(it, "Stephen King") == "outdated" and I.grade(it, "I don't know.") == "other"


def test_items_with_options_are_graded_by_letter():
    L = I.Line("x", "2024-01-01 Mon", 1.0)
    it = I.Item("i", "MemBench", "q", "2024-01-02 Tue", L, (L,), (), ("B",), ("C",), (("A", "1"), ("B", "2"), ("C", "3"), ("D", "4")))
    assert [I.grade(it, r) for r in ("B", "B. 2", "The answer is C.", "D", "none")] == ["right", "right", "outdated", "other", "other"]
    assert I.prompt(it, "needed", "A")[0]["content"].endswith("Reply with the letter of the right option only.")


def test_items_from_beam_messages():
    say = lambda i, h, t: {"sid": str(i), "when": f"2024-04-01T10:{h:02d}:00", "turns": [{"tid": str(i), "speaker": "user", "text": t}, {"tid": f"{i}a", "speaker": "assistant", "text": "Fine."}]}  # noqa: E731
    d = [say(1, 0, "I set up the project library yesterday. My Zotero library has 45 sources now. The tags work."), say(2, 5, "Can you explain how to boil an egg without breaking it, please?"),
         say(3, 9, "Good news today. I have 1,052 sources in my Zotero library after the import. What next?")]
    q = {"qid": "b/1", "did": "b", "qtype": "knowledge_update", "text": "How many sources are in my Zotero library?", "gold": "1,052 sources", "flags": [], "evidence": [["1", "superseded"], ["3", "current"]]}
    it, = I.from_beam({"dialogues": [{"did": "b", "sessions": d}], "questions": [q, {**q, "qid": "b/2", "gold": "many"}]})
    assert it.right == ("1052",) and it.old == ("45",) and "Zotero" in it.outdated[0].text and it.needed.stamp == "2024-04-01 Mon 10:09" and len(it.others) == 1
    assert [I.grade(it, r) for r in ("You have 1,052 sources.", "45", "Forty five sources", "I don't know.")] == ["right", "outdated", "other", "other"]
    assert I.value_words("On May 3 or in april, you may pay two 02 1.5") == {"may", "3", "april", "2", "1.5"}


def test_items_from_labelled_dialogues():
    (cases, _), _ = _toy_cases()
    its = {i.iid: i for i in I.from_longmemeval(cases, 3)}
    assert set(its) == {"home-apr", "home-aug", "home-now", "best-now", "mia-now"}
    it = its["home-now"]
    assert "Austin" in it.needed.text and "Denver" in it.outdated[0].text and it.asked.startswith("2024-11-01")
    assert not any(v in x.text for x in it.others for v in ("Austin", "Denver"))
    p = {i.iid: i for i in I.about_the_past(list(its.values()))}["home-now@past"]
    assert p.needed == it.outdated[-1] and p.outdated == (it.needed,) and p.right == it.old and p.old == it.right
    assert p.question.startswith("As of ") and p.question.endswith(it.question) and it.outdated[-1].stamp < "2024" + "-1" and p.source == "LongMemEval, past"
    assert it.needed not in I.lines_of(p, "needed") and it.needed in I.lines_of(p, "outdated") and p.needed not in I.lines_of(p, "outdated")
