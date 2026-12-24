"""TempReason facts as a store sees them: tools for Tables 1 and 2 (PLAN_KINDS.md). Months are strings 'YYYY-MM'.
A fact: (key, value, begin, end). A fact holds from its first to its last month. A closing in month m takes effect after m."""
from __future__ import annotations
import collections, csv, re

NAMES = {"P35": "head of state", "P127": "owner", "P69": "school", "P6": "head of government", "P488": "chair", "P286": "coach", "P102": "party", "P108": "employer", "P54": "sports team", "P39": "position held"}
_T = {"P6": (r"^(.*) is the head of the government of (.*)$", 1), "P35": (r"^(.*) is the head of the state of (.*)$", 1), "P286": (r"^(.*) is the head coach of (.*)$", 1), "P488": (r"^(.*) is the chair of (.*)$", 1),
      "P127": (r"^(.*?) is owned by (.*)$", 2), "P102": (r"^(.*?) is a member of the (.*)$", 2), "P69": (r"^(.*?) attended (.*)$", 2), "P54": (r"^(.*?) plays for (.*)$", 2), "P108": (r"^(.*?) works for (.*)$", 2),
      "P39": (r"^(.*?) holds the position of (.*)$", 2)}

def value(sentence: str, rel: str) -> str:
    m = re.match(_T[rel][0], sentence)
    return (m.group(_T[rel][1]) if m else sentence).strip()

def load(facts: str, questions: str | None = None):
    rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t", quoting=3))
    F = [dict(key=(r["subject"], r["relation"]), subject=r["subject"], rel=r["relation"], v=value(r["sentence"], r["relation"]), a=r["from"], z=r["to"]) for r in rd(facts)]
    Q = [dict(key=(r["subject"], r["relation"]), subject=r["subject"], rel=r["relation"], n=r["n"], t=r["month"], gold=[g.strip() for g in r["gold"].split(" | ")], text=r["question"]) for r in rd(questions)] if questions else []
    return F, Q

def by_key(F):
    K = collections.defaultdict(list)
    for f in F: K[f["key"]].append(f)
    for v in K.values(): v.sort(key=lambda f: (f["a"], f["z"]))
    return K

def pairs(F, cut: int = 7):
    """(old, new): every fact and the next one of its key with a later begin and another value. cut=4 compares years."""
    out = []
    for V in by_key(F).values():
        for i, x in enumerate(V):
            y = next((y for y in V[i + 1:] if y["a"][:cut] > x["a"][:cut] and y["v"] != x["v"]), None)
            if y is not None: out.append((x, y))
    return out

def outcome(x, y, cut: int = 7) -> str:
    return "still true" if x["z"][:cut] > y["a"][:cut] else "exact" if x["z"][:cut] == y["a"][:cut] else "ended before"

def months(a: str, b: str) -> int:
    """months from a to b"""
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])

# ---------------------------------------------------------------------------------------------------- dates that may be bare years
def span(m: str) -> tuple[str, str]:
    """January may stand for a bare year: then the true month is any month of that year."""
    return (m[:4] + "-01", m[:4] + "-12") if m[5:7] == "01" else (m, m)

def sure(x, y) -> str:
    """What can be said about a pair (old, new) if every January may be a bare year: 'still true' (the old fact surely goes on after the
    month in which the new one began), 'over' (it surely ended by then), 'cannot tell'."""
    (b0, b1), (z0, z1) = span(y["a"]), span(x["z"])
    return "still true" if z0 > b1 else "over" if z1 <= b0 else "cannot tell"

# --------------------------------------------------------------------------------------------- wording of the two values (finer kinds)
_LEG = re.compile(r"\b(parliament|assembly|house of|senate|senator|congress|knesset|sabha|bundestag|landtag|duma|diet|legislat\w*|chamber of|d[aá]il|seanad|riksdag|storting|folketing|sejm|cortes|deput\w+|eduskunta|council of|state council|councill?or|mp|mep|national council|house of commons|house of lords|representative)\b", re.I)
_MEM = re.compile(r"\b(member|deputy|senator|representative|mp|mep|councill?or|delegate)\b", re.I)
def national(v: str) -> bool:
    return "national" in v.lower() and bool(re.search(r"team|selection|squad|under-|u-?\d\d|olympic", v, re.I))
def seat(v: str) -> bool:
    """a seat in a parliament, council or house (not the post of its chair or leader)"""
    return bool(_MEM.search(v) and _LEG.search(v)) and not re.search(r"\b(minister|secretary|leader|speaker|president|chair\w*|whip|mayor)\b", v, re.I)
_STOP = {"of", "the", "and", "for", "in", "de", "to", "a"}
def core(v: str) -> frozenset:
    """words without numbers, ordinals and small words"""
    return frozenset(w for w in re.findall(r"[^\W\d_]+", v.lower()) if w not in _STOP and len(w) > 1 and w not in ("st", "nd", "rd", "th", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"))
def alike(a: str, b: str) -> float:
    A, B = core(a), core(b)
    return len(A & B) / max(1, len(A | B))

# ------------------------------------------------------------------------------------------------------------------- classes and rules
def sort_of(x, y) -> str:
    """The finer kind of a pair (old fact, new fact): the relation, and for positions and teams what the wording of the two values says."""
    r = x["rel"]
    if r == "P54":
        a, b = national(x["v"]), national(y["v"])
        return "P54 national team, then national team" if a and b else "P54 club, then club" if not a and not b else "P54 club, then national team" if b else "P54 national team, then club"
    if r == "P39":
        a, b, s = seat(x["v"]), seat(y["v"]), alike(x["v"], y["v"])
        return ("P39 seat, then next seat of the same house" if s >= .6 else "P39 seat, then seat in another house") if a and b else "P39 seat, then a post" if a else "P39 post, then a seat" if b else "P39 post, then a similar post" if s >= .5 else "P39 post, then another post"
    return r

def shown(V, t: str, close):
    """Facts that the store shows in month t. V: facts of one key. close(x, y): does the arrival of y end x?"""
    known = [f for f in V if f["a"] <= t]
    return [x for x in known if not any(y["a"] > x["a"] and y["a"] < t and y["v"] != x["v"] and close(x, y) for y in known)]

def judge(V, q, close):
    """right, all right, outdated, clean and the number of facts shown"""
    t, S = q["t"], shown(V, q["t"], close)
    ids = {id(f) for f in S}
    right = any(f["v"] in q["gold"] for f in S)
    every = all(id(f) in ids for f in V if f["a"] <= t <= f["z"])
    old = any(f["z"] < t for f in S)
    return right, every, old, right and not old, len(S)
