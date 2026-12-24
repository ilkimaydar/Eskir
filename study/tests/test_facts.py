"""Tests of the counting code of the kinds (tr.py, wd.py, make_table3.py). Usage: python3 -B test_kinds.py"""
import collections, os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", d) for d in ("reading", "facts", "published", "evaluation")]; sys.argv = ["x", "out"]
import tr, wd, make_table3 as t3
f = lambda v, a, z, rel="P108", s="Q1": dict(key=(s, rel), subject=s, rel=rel, v=v, a=a, z=z)

def test_pairs_and_outcomes():
    V = [f("A", "2000-01", "2005-06"), f("B", "2003-04", "2006-01"), f("C", "2006-01", "2008-01"), f("C", "2009-01", "2010-01"), f("D", "2009-01", "2011-01")]
    P = {(x["v"], x["a"]): (y["v"], tr.outcome(x, y)) for x, y in tr.pairs(V)}
    assert P == {("A", "2000-01"): ("B", "still true"), ("B", "2003-04"): ("C", "exact"), ("C", "2006-01"): ("D", "ended before")}      # same value or same begin is no successor
def test_bare_years():
    assert tr.span("2003-01") == ("2003-01", "2003-12") and tr.span("2003-02") == ("2003-02", "2003-02")
    s = lambda z, a: tr.sure(f("A", "1990-01", z), f("B", a, "2020-01"))
    assert s("2003-01", "2003-01") == "cannot tell" and s("2004-01", "2003-01") == "still true" and s("2003-05", "2003-01") == "cannot tell" and s("2003-05", "2003-07") == "over" and s("2003-01", "2004-01") == "over"
def test_sorts():
    k = lambda a, b, r: tr.sort_of(f(a, "", "", r), f(b, "", "", r))
    assert k("Member of the 12th Bundestag", "Member of the 13th Bundestag", "P39") == "P39 seat, then next seat of the same house"
    assert k("Member of the European Parliament", "member of the French National Assembly", "P39") == "P39 seat, then seat in another house"
    assert k("Member of the 12th Bundestag", "Federal Minister of Finance", "P39") == "P39 seat, then a post" and k("Mayor of Lyon", "member of the French National Assembly", "P39") == "P39 post, then a seat"
    assert k("Arsenal F.C.", "England national football team", "P54") == "P54 club, then national team" and k("Arsenal F.C.", "Everton F.C.", "P54") == "P54 club, then club"
def test_store():
    V = [f("A", "2000-01", "2005-06"), f("B", "2003-04", "2006-01"), f("C", "2006-02", "2008-01")]; no, yes = (lambda x, y: False), (lambda x, y: True); q = lambda t, *g: {"t": t, "gold": list(g)}
    assert tr.judge(V, q("2004-01", "A", "B"), no) == (True, True, False, True, 2) and tr.judge(V, q("2004-01", "A", "B"), yes) == (True, False, False, True, 1)      # closing hides A, which still holds
    assert tr.judge(V, q("2007-01", "C"), no) == (True, True, True, False, 3) and tr.judge(V, q("2007-01", "C"), yes) == (True, True, False, True, 1)
    assert tr.judge(V, q("2003-04", "A", "B"), yes)[1]                                                                                                       # a closing takes effect after the month in which the new fact begins
def test_answers_of_the_service():
    T = wd.table('?s\t?st\t?v\t?b\t?bp\n<http://www.wikidata.org/entity/Q1>\t<http://www.wikidata.org/entity/statement/Q1-A>\t<http://www.wikidata.org/entity/Q7>\t"2001-05-03T00:00:00Z"^^<http://www.w3.org/2001/XMLSchema#dateTime>\t11\nbroken line\n')
    assert T == [{"s": "Q1", "st": "statement/Q1-A", "v": "Q7", "b": "2001-05-03T00:00:00Z", "bp": "11"}] and wd.cell('"a \\"b\\""@en') == 'a "b"' and wd.day("-0044-03-15T00:00:00Z") == (-44, 3, 15) and wd.day("t123") is None
def row(st, v, b, bp, e=None, ep=None, r="NormalRank", er=None, s="Q1"): return dict(s=s, st=st, v=v, r=r, b=b, bp=bp, er=er or e, e=e, ep=ep, h=None)
def test_facts_of_wikidata():
    C = collections.Counter(); D = "%s-01T00:00:00Z"
    R = [row("a", "Q7", D % "2000-01", "9", D % "2005-01", "9"), row("b", "Q8", D % "2003-04", "10"), row("c", "Q9", D % "1990-01", "8", D % "1995-01", "9"), row("d", "Q9", D % "1990-01", "9", r="DeprecatedRank"),
         row("e", "Q9", D % "1990-01", "9", D % "1995-01", "9"), row("e", "Q9", D % "1991-01", "9", D % "1995-01", "9"), row("g", "Q9", D % "1999-01", "9", D % "1995-01", "9"), row("h", "Q9", D % "1999-01", "9", er="t5")]
    F = wd.facts(R, C); assert [(x[1], x[3], x[5], x[6]) for x in F] == [("Q7", 9, 9, False), ("Q8", 10, 0, False), ("Q9", 9, 0, True)]
    assert C == {"begin coarser than a year": 1, "rank deprecated or no date": 1, "statement with several begins or ends": 1, "end before begin": 1}
def test_counts_of_wikidata():
    x = lambda v, b, bp, e, ep: ("Q1", v, b, bp, e, ep, False, False)
    V = [x("A", (2000, 1, 1), 9, (2003, 1, 1), 9), x("B", (2003, 5, 1), 10, (2006, 7, 9), 11), x("C", (2006, 3, 1), 11, (2008, 1, 1), 9), x("D", (2010, 1, 1), 9, None, 0)]
    c = dict(zip(wd.COLS, wd.count(V, {"A": {"k"}, "B": {"k"}, "C": {"m"}, "D": {"m"}})[0]))
    assert (c["known"], c["exact"], c["still"], c["before"], c["noend"]) == (3, 1, 1, 1, 0)                     # A ends in the year in which B begins: exact by year; B goes on after C begins; C ends two years before D
    assert (c["same"], c["same_still"], c["other"], c["other_still"], c["day"], c["day_still"], c["gap_year"]) == (2, 0, 1, 1, 1, 1, 1) and wd.disjoint([v for v in V if v[4]]) == 2
def test_agreement():
    assert t3.kappa("AABB", "AABB") == (1, 1) and abs(t3.kappa("AABB", "ABAB")[1]) < 1e-9
if __name__ == "__main__":
    T = [(n, g) for n, g in list(globals().items()) if n.startswith("test_")]
    for n, g in T: g(); print("ok", n)
    print(len(T), "tests passed")
