"""python -m eskir.selftest: the formulas on numbers that can be checked by hand, and an example with five employers of one person. Takes less than a second."""
import random
import sys

from . import DESIGNS, Memory, Note, Rates, Reader, __version__, bound, choose, conformal_cut, count_rates, foretell, may_close, may_mark, threshold

JOBS = [Note("Daniel Kahneman works for the Hebrew University of Jerusalem", 1961, kind="employer"), Note("Daniel Kahneman works for the University of Michigan", 1965, kind="employer"),
        Note("Daniel Kahneman works for the Center for Advanced Study in the Behavioral Sciences", 1972, kind="employer"), Note("Daniel Kahneman works for the University of British Columbia", 1978, kind="employer"),
        Note("Daniel Kahneman works for the University of California, Berkeley", 1986, kind="employer")]


def example(design):
    """a test that takes every new employer for a replacement, a router that reads the tense, a list of kinds without employers"""
    m = Memory(design, replaces=lambda old, new, q: old.kind == new.kind, about_past=lambda q: " did " in q, kinds={"head of state"})
    for n in JOBS:
        m.arrive(n)
    first = any("Jerusalem" in n.text for n in m.ask("Who does Daniel Kahneman work for?", now=1968))
    second = any("British Columbia" in n.text for n in m.ask("Who did Daniel Kahneman work for in March 1985?", now=1987))
    return first, second


def refused(call):
    try:
        call()
    except (ValueError, TypeError) as e:
        return len(str(e)) > 20
    return False


def main():
    ok = []

    def check(name, good):
        ok.append(bool(good))
        print(f"{'PASS' if good else 'FAIL'}  {name}")
    r = Reader(b=0.2, c=0.6, c0=0.5, c1=0.4)
    check("threshold b / (b + c)", abs(threshold(r) - 0.25) < 1e-12)
    check("closing at once: 10 percent still hold, no question about the past", may_close(0.1, r) and not may_close(0.1, r, past=0.2) and may_mark(0.1, r))
    check("foretold change of a design", abs(foretell(Rates(0.8, 0.05, 0.3, 0.02), r, past=0.25, others=2) - (0.75 * (0.2 * 0.8 - 0.4 * 0.05) - 0.25 * 0.6 * 0.3 - 2 * 0.5 * 0.02)) < 1e-12)
    check("choice between designs", choose({"close": Rates(0.9, 0.05, 0.9, 0), "route": Rates(0.8, 0.05, 0.1, 0)}, r, past=0.3).design == "route" and choose({"close": Rates(0.1, 0.5, 1, 0)}, r).design == "show all")
    check("rates from labelled questions", count_rates([("now", True, False), ("now", True, True), ("now", False, False), ("past", False, True), ("other", False, False)]) == Rates(1 / 3, 1 / 3, 1.0, 0.0))
    check("value of waiting is largest at the threshold", max(range(101), key=lambda i: bound(i / 100, r.b, r.c)) == 25)
    rng, lost = random.Random(1), 0
    for _ in range(4000):                                                # promised: at most 10 percent of new questions lose a note
        s = [rng.random() for _ in range(41)]
        lost += s[-1] > conformal_cut(s[:-1], 0.1)
    check(f"cut with a promised limit of 10 percent: {lost / 40:.1f} percent lost in 4,000 trials (9.8 expected, chance allows 11.5)", lost / 4000 < 0.115)
    wrong = (lambda: Memory("mark & route"), lambda: foretell(Rates(0.8, 0.05, 0.3, 0.02), r, past=20), lambda: may_close(still_holds=10, reader=r), lambda: threshold(Reader(b=18, c=57, c1=40, c0=50)),
             lambda: Memory("show all").arrive("Ada works for the city library"))
    check("a wrong name, percent in place of shares and a text in place of a note are refused with a message", all(map(refused, wrong)))
    want = {"show all": (True, True), "print marks": (True, True), "close at once": (False, False), "close listed kinds": (True, True), "mark and route": (False, True), "mark listed kinds and route": (True, True), "test when asked": (False, False), "test and route": (False, True)}
    for d in DESIGNS:
        check(f"five employers of one person, {d}: needed notes in view {example(d)}", example(d) == want[d])
    m = Memory("print marks", replaces=lambda old, new, q: old.kind == new.kind)
    for n in JOBS[:2]:
        m.arrive(n)
    check("print marks: the older note stays and says when it was replaced", [n.text.partition("(")[2] for n in m.ask("Who does Daniel Kahneman work for?")] == ["replaced on 1965)", ""])
    print(f"eskir {__version__}: {sum(ok)} of {len(ok)} checks passed")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
