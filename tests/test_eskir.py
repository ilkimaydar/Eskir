"""python -m pytest tests: the cost model against sums over single questions, the promised limit against its definition, and every design of the memory against one sentence of its description."""
import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eskir import DESIGNS, Memory, Note, Rates, Reader, choose, conformal_cut, count_rates, foretell, may_close, threshold

share = st.integers(0, 20).map(lambda i: i / 20)
readers = st.builds(Reader, b=share, c=share, c0=share, c1=share)
questions = st.lists(st.tuples(st.sampled_from(["now", "past", "other"]), st.booleans(), st.booleans()), min_size=1, max_size=60)


@settings(max_examples=300, deadline=None)
@given(questions, readers)
def test_foretold_change_is_the_sum_over_the_questions(asked, reader):
    """kind of the question, are all outdated notes hidden, is a needed note hidden"""
    changed = sum(kind != "other" for kind, _, _ in asked)
    if not changed:
        return
    total = 0.0
    for kind, clean, lost in asked:
        if kind == "now":
            total += -reader.c1 if lost else reader.b if clean else 0.0
        elif lost:
            total -= reader.c if kind == "past" else reader.c0
    past = sum(kind == "past" for kind, _, _ in asked) / changed
    assert foretell(count_rates(asked), reader, past=past, others=(len(asked) - changed) / changed) == pytest.approx(total / changed, abs=1e-9)


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 40), st.data(), readers)
def test_closing_pays_below_the_threshold(n, data, reader):
    """n questions about a changed fact, k of them need the older note: hiding it helps the others and harms these"""
    k = data.draw(st.integers(0, n))
    gain = (n - k) * reader.b - k * reader.c
    if abs(gain) > 1e-9:
        assert may_close(0.0, reader, past=k / n) == (gain > 0)
        assert (k / n < threshold(reader)) == (gain > 0)


@settings(max_examples=200, deadline=None)
@given(st.dictionaries(st.sampled_from("abcde"), st.builds(Rates, share, share, share, share), max_size=5), readers, share, st.integers(0, 3))
def test_the_chosen_design_is_the_best_one(designs, reader, past, others):
    all_gains = {name: foretell(r, reader, past, others) for name, r in designs.items()}
    best = choose(designs, reader, past, others)
    assert best.gain == pytest.approx(max([0.0, *all_gains.values()]))
    assert best.design == "show all" if best.gain == 0 else all_gains[best.design] == best.gain


@settings(max_examples=300, deadline=None)
@given(st.lists(st.integers(0, 30), min_size=2, max_size=60), st.sampled_from([0.05, 0.1, 0.25, 0.5]))
def test_the_promised_limit_on_lost_notes(critical, alpha):
    """each question once the new one: at most the promised share of them has a critical score above the cut from the others"""
    lost = sum(z > conformal_cut(critical[:i] + critical[i + 1:], alpha) for i, z in enumerate(critical))
    assert lost <= alpha * len(critical) + 1e-9


@settings(max_examples=100, deadline=None)
@given(st.integers(1, 150), st.sampled_from([0.05, 0.1, 0.2]), st.sampled_from([0.8, 0.95]))
def test_the_limit_with_a_confidence_is_the_binomial_one(n, alpha, confidence):
    """scores 0, 1, ..., n - 1: the cut leaves m questions above it, the largest m for which m or fewer in n happen with a probability of at most 1 - confidence"""
    below = lambda m: sum(math.comb(n, i) * alpha**i * (1 - alpha) ** (n - i) for i in range(m + 1))
    cut = conformal_cut(list(range(n)), alpha, confidence)
    m = -1 if cut == math.inf else sum(z > cut for z in range(n))
    assert m == max([m for m in range(n) if below(m) <= 1 - confidence], default=-1)


facts = st.lists(st.tuples(st.integers(0, 3), st.integers(0, 6), st.integers(0, 2)), min_size=1, max_size=14)


@pytest.mark.parametrize("design", DESIGNS)
@settings(max_examples=120, deadline=None)
@given(facts, st.integers(0, 14), st.booleans())
def test_every_design_shows_what_its_description_says(design, facts, now, past):
    """subject, moment from which a fact holds, delay until it was written: a fact is replaced by a later one about the same subject. Subjects 0 and 1 are kinds with one value at a time"""
    notes = [Note(f"subject {s} fact {i}", valid=v, recorded=v + d, kind=str(s)) for i, (s, v, d) in enumerate(facts)]
    notes.sort(key=lambda n: n.written)
    same = lambda old, new, question=None: old.kind == new.kind
    when = lambda n: (n.valid, n.written)
    on_arrival, when_asked, router, listed = DESIGNS[design]
    memory = Memory(design, replaces=same, about_past=lambda q: past, kinds={"0", "1"}, rank=lambda text, some: range(len(some)), near=99, candidates=99, tested=99)
    for n in notes:
        memory.arrive(n)
    known = [n for n in notes if n.written <= now]
    replaced = []
    for i, n in enumerate(known):
        if any(same(n, m) and when(m) > when(n) and (when_asked or j > i) for j, m in enumerate(known)) and (not listed or n.kind in {"0", "1"}):
            replaced.append(n)
    if not (on_arrival or when_asked) or router and past:
        replaced = []
    assert memory.ask("what holds?", k=99, now=now) == sorted((n for n in known if n not in replaced), key=when)


def test_wrong_shares_and_names_are_refused():
    for bad in (lambda: Memory("best"), lambda: Memory("close at once"), lambda: Memory().arrive("a text"), lambda: may_close(20, Reader(0.2, 0.6, 0.5)), lambda: foretell(Rates(80, 0, 0, 0), Reader(0.2, 0.6, 0.5))):
        with pytest.raises((TypeError, ValueError)):
            bad()
