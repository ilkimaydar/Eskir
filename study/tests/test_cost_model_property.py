"""Property-based tests of the cost model, the value of waiting, the router and the limit against slow counts, question by question (oracles with 'brute' in their names)."""
from __future__ import annotations

import math
from itertools import product

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from qtime.limit import threshold
from qtime.waiting import Costs, Rates, border, bound, gains, mix, needs_older, value

SHARE = st.integers(0, 20).map(lambda i: i / 20)
STATE = {"now": ("same", "clean", "lost"), "past": ("same", "lost"), "other": ("same", "lost")}


def brute_change(questions, k):
    """Adds up what every single question gains or loses, divided by the questions about a changed pair."""
    each = {("now", "clean"): k.b, ("now", "lost"): -k.c1, ("past", "lost"): -k.c, ("other", "lost"): -k.c0}
    return sum(each.get(q, 0.0) for q in questions) / sum(kind != "other" for kind, _ in questions)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.sampled_from([(k, s) for k in STATE for s in STATE[k]]), min_size=2, max_size=40), SHARE, SHARE, SHARE, SHARE)
def test_cost_model_equals_a_brute_count(questions, b, c, c0, c1):
    n = {k: sum(q[0] == k for q in questions) for k in STATE}
    if not n["now"] or not n["past"]:
        return
    k = Costs(b=b, c=c, c0=c0, c1=c1)
    share = lambda kind, state: sum(q == (kind, state) for q in questions) / max(1, n[kind])          # noqa: E731
    r = Rates(p1=share("now", "clean"), p2=share("now", "lost"), p3=share("past", "lost"), p4=share("other", "lost"))
    pairs = n["now"] + n["past"]
    assert mix(gains(r, k), n["past"] / pairs, n["other"] / pairs) == pytest.approx(brute_change(questions, k), abs=1e-9)


def brute_best(pi, b, c, sees_question):
    """The best of all rules that hide or show the note of an old fact that is over; with the question in view, one choice for each kind of question."""
    choices = product((0, 1), repeat=2) if sees_question else ((0, 0), (1, 1))
    return max(now * (1 - pi) * b - past * pi * c for now, past in choices)


@settings(max_examples=300, deadline=None)
@given(SHARE, SHARE, SHARE)
def test_value_of_waiting_equals_a_brute_search(pi, b, c):
    k = Costs(b=b, c=c, c0=0.0)
    oracle = brute_best(pi, b, c, True) - brute_best(pi, b, c, False)
    assert bound(pi, b, c) == pytest.approx(oracle, abs=1e-9)
    assert value([(1.0, 0.0)], pi, 0.0, k) == pytest.approx(oracle, abs=1e-9)


@settings(max_examples=300, deadline=None)
@given(SHARE, SHARE, SHARE, SHARE)
def test_threshold_of_closing_equals_a_brute_count(pi, s, b, c):
    q = needs_older(pi, s)
    brute = (1 - pi) * ((1 - s) * b - s * c) - pi * c
    if b + c > 0 and abs(brute) > 1e-9:
        assert (q < b / (b + c)) == (brute > 0)


@settings(max_examples=300, deadline=None)
@given(SHARE, SHARE, SHARE, SHARE)
def test_router_rule_equals_a_brute_comparison(pi, b, c, r):
    small, large = sorted((pi * c, (1 - pi) * b))
    if large <= 0:
        return
    m = small / large
    routed = (1 - r) * (1 - pi) * b - r * pi * c
    brute = min(routed, routed - ((1 - pi) * b - pi * c))                   # over showing everything and over closing on arrival
    if abs(brute) > 1e-9:
        assert (r < m / (1 + m)) == (brute > 0)
    if r < 1 and brute > 1e-9:
        assert pi >= border(b, c, r, r) - 1e-9                              # the statement for unequal errors agrees


def brute_lost(scores, alpha):
    """Every score serves once as the new question and the others as calibration: how many new questions lose a needed note?"""
    return sum(z > threshold(scores[:i] + scores[i + 1:], alpha) for i, z in enumerate(scores))


@settings(max_examples=200, deadline=None)
@given(st.lists(st.integers(-5, 5).map(float), min_size=2, max_size=45), st.sampled_from([0.02, 0.05, 0.1, 0.25, 0.5]))
def test_limit_holds_for_every_list_of_scores_with_ties(scores, alpha):
    assert brute_lost(scores, alpha) <= math.floor(alpha * len(scores) + 1e-9)
