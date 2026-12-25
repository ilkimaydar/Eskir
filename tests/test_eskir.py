"""python -m pytest tests: the cost model and the worth of waiting against sums over single questions, the promised limit against its definition, and every design of the memory against one
sentence of its description."""
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eskir import DESIGNS, Memory, Note, Rates, Reader, choose, conformal_cut, count_rates, critical_score, foretell, may_close, threshold
from eskir.limit import cross_thresholds, folds, loss_allowed
from eskir.waiting import Costs, against_trivial, border, bound, end_adds, measured, needs_older, question_adds, safe_to_close, value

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


def gain_by_brute_force(seen, reader):
    """questions as (what the memory sees, share, is the older note needed?): for each thing that it sees it hides the older note or not, whichever gains more"""
    total = 0.0
    for sight in {x for x, _, _ in seen}:
        total += max(0.0, sum(w * (-reader.c if needed else reader.b) for x, w, needed in seen if x == sight))
    return total


@settings(max_examples=300, deadline=None)
@given(share, share, st.integers(1, 20).map(lambda i: i / 20), share)
def test_the_worth_of_a_question_and_of_an_end_equals_brute_force(back, holds, b, c):
    """a question looks back or not, the older fact still holds or not; a memory that sees neither, the first, or both"""
    reader = Costs(b, c, 0.0)
    kinds = [((looks, still), (back if looks else 1 - back) * (holds if still else 1 - holds), looks or still) for looks in (True, False) for still in (True, False)]
    blind, router, both = (gain_by_brute_force([(sight(k), w, needed) for k, w, needed in kinds], reader) for sight in (lambda k: None, lambda k: k[0], lambda k: k))
    need = sum(w for _, w, needed in kinds if needed)
    assert needs_older(back, holds) == pytest.approx(need)
    assert question_adds(back, holds, b, c) == pytest.approx(router - blind, abs=1e-12)
    assert end_adds(back, holds, b, c) == pytest.approx(both - router, abs=1e-12)
    assert bound(need, b, c) == pytest.approx(both - blind, abs=1e-12)
    if abs((1 - need) * b - need * c) > 1e-9:
        assert safe_to_close(back, holds, b, c) == (blind > 0)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(share, share), max_size=5), share, st.integers(0, 3), readers, st.integers(0, 19).map(lambda i: i / 20), share)
def test_the_value_of_waiting_equals_brute_force(points, back, others, reader, r1, r2):
    """tests with a share t of the outdated notes found and a share f of needed ones hit. On arrival the notes are hidden from every question; later only from those that a router reads as being about the present"""
    k = Costs(reader.b, reader.c, reader.c0)

    def best(present, past, other):                                       # the shares of the three kinds of question from which marked notes are hidden
        return max(t * ((1 - back) * present * k.b - back * past * k.c) - others * other * k.c0 * f for t, f in [(0.0, 0.0), *points])
    late, early = best(1 - r1, r2, 1 - r1), best(1, 1, 1)
    assert value(points, back, others, k, r1, r2) == pytest.approx(late - early, abs=1e-9)
    if back > border(k.b, k.c, r1, r2):
        assert late >= early - 1e-9


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["now", "past", "other"]), st.integers(0, 4), *[st.booleans()] * 4), min_size=1, max_size=40))
def test_the_measured_curve_equals_brute_force(answers):
    """kind of the question, dialogue, and right or wrong with all notes, with the early, the late and the better design"""
    q = {f"q{i}": a for i, a in enumerate(answers)}
    right = {d: {k: a[2 + j] for k, a in q.items()} for j, d in enumerate(("plain", "early", "late", "better"))}
    out = measured({k: a[0] for k, a in q.items()}, {k: str(a[1]) for k, a in q.items()}, right, "early", "late", "better", n_boot=20)
    of = {kind: [a for a in answers if a[0] == kind] for kind in ("now", "past", "other")}
    changed = len(of["now"]) + len(of["past"])
    assert out["n"] == {k: len(v) for k, v in of.items()}
    if not changed:
        return
    mean = lambda kind, j: sum(a[j] - a[2] for a in of[kind]) / max(len(of[kind]), 1)
    for r in [*out["curve"], out["own share"]]:
        early, late, better = ((1 - r["pi"]) * mean("now", j) + r["pi"] * mean("past", j) + len(of["other"]) / changed * mean("other", j) for j in (3, 4, 5))
        for name, want in (("early", early), ("late", late), ("better", better), ("waiting", late - max(early, 0)), ("seeing better", better - late)):
            assert r[name][0] == pytest.approx(want, abs=2e-3) and r[name][1] <= r[name][2]      # the share is printed with four digits
    assert len(out["curve"]) == (21 if of["now"] and of["past"] else 1)
    assert out["own share"]["pi"] == pytest.approx(len(of["past"]) / changed, abs=1e-4)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.lists(st.integers(0, 11), max_size=4), max_size=4), st.lists(st.integers(0, 6), min_size=8, max_size=8), st.sets(st.integers(0, 11)))
def test_the_critical_score_equals_brute_force(needed, scores, shown):
    """the smallest cut at which every needed fact that was in view keeps a note; notes 8 to 11 have no score and are never hidden"""
    score = lambda i: scores[i] if i < 8 else -math.inf
    groups = [[i for i in g if i in shown] for g in needed if shown & set(g)]
    fine = [cut for cut in [-math.inf, *sorted(set(scores))] if all(any(score(i) <= cut for i in g) for g in groups)]
    assert critical_score(needed, np.array(scores, float), shown) == (min(fine) if groups else None)


def test_cuts_by_fold_come_from_the_other_folds():
    names = [f"dialogue {i}" for i in range(23)]
    fold = folds(names, 4)
    assert fold == folds(names[::-1], 4) and sorted(list(fold.values()).count(f) for f in range(4)) == [5, 6, 6, 6]
    critical = {n: None if i % 7 == 0 else float(i) for i, n in enumerate(names)}
    for f, cut in cross_thresholds(critical, fold, 0.2).items():
        assert cut == conformal_cut([z for n, z in critical.items() if z is not None and fold[n] != f], 0.2)
    assert loss_allowed(0.1, 100) == pytest.approx(0.14935)
    assert against_trivial([0.1, 0.3], [0.2, 0.3], constant=0.2) == {"error": 0.05, "error of 'nothing'": 0.25, "error of 'a constant'": 0.05, "ratio": 1.0, "passes": False}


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
    on_arrival, when_asked, router, listed, printed = DESIGNS[design]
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
    if printed:                                                           # nothing is hidden: the mark names the moment of the first note that replaced this one
        by = {n: next(m for m in known[i + 1:] if same(n, m) and when(m) > when(n)) for i, n in enumerate(known) if n in replaced}
        expected = [Note(f"{n.text} (replaced on {by[n].valid})", n.valid, n.recorded, n.kind) if n in by else n for n in known]
    else:
        expected = [n for n in known if n not in replaced]
    assert memory.ask("what holds?", k=99, now=now) == sorted(expected, key=when)


def test_wrong_shares_and_names_are_refused():
    for bad in (lambda: Memory("best"), lambda: Memory("close at once"), lambda: Memory().arrive("a text"), lambda: may_close(20, Reader(0.2, 0.6, 0.5)), lambda: foretell(Rates(80, 0, 0, 0), Reader(0.2, 0.6, 0.5))):
        with pytest.raises((TypeError, ValueError)):
            bad()


def test_the_self_test_passes():
    from eskir import selftest
    assert selftest.main() == 0
