"""Real histories read by a model: what closing an old fact does to answers (TempReason, facts of Wikidata with known ends).
A store hears only beginnings: "[1968-11] user: Alex Morgan works for X." The subject's name is replaced, the values stay. A question is about the present
(asked in the month t that the source names, the log ends there) or about the past (the same month, asked after the whole history, and an older note is
needed). The recorded ends tell which values are right. A list of notes is a set of positions in x["P"]; `closed_by_rule` is what remains if every older note
is closed when a newer fact begins. The four fillers speak of somebody else and never change."""
from __future__ import annotations

import collections, hashlib, re
from typing import Any, Callable

import tr
from memeval.scoring import contains

NOTE = {"P35": "{} is the head of state of Norwell.", "P127": "Norwell House is owned by {}.", "P69": "Alex Morgan attends {}.", "P6": "{} is the head of the government of Norwell.", "P488": "{} is the chair of the Norwell Society.",
        "P286": "{} is the head coach of the Norwell team.", "P102": "Alex Morgan is a member of the {}.", "P108": "Alex Morgan works for {}.", "P54": "Alex Morgan plays for {}.", "P39": "Alex Morgan holds the position of {}."}
ASK = {"P35": "Who is the head of state of Norwell?", "P127": "Who owns Norwell House?", "P69": "Which school does Alex Morgan attend?", "P6": "Who is the head of the government of Norwell?", "P488": "Who is the chair of the Norwell Society?",
       "P286": "Who is the head coach of the Norwell team?", "P102": "Which party is Alex Morgan a member of?", "P108": "Which employer does Alex Morgan work for?", "P54": "Which team does Alex Morgan play for?", "P39": "Which position does Alex Morgan hold?"}
SAFE = ("P127", "P69", "P35", "P6", "P488", "P102", "P286")               # the strict list of the data step: at most 3 percent wrong closings on half A
HEAD = ("You help a person by remembering their past conversations. Answer the question with the memories below.\n"
        "Each line is one memory and starts with the date on which it was said. The lines are in order of time; a later statement can replace an earlier one.\n"
        "Use only these memories. If they do not contain the answer, reply exactly: I don't know.\n\nMemories:\n")
MONTHS = "January February March April May June July August September October November December".split()
h = lambda *x: hashlib.sha256(("facts read 20261224|" + "|".join(map(str, x))).encode()).hexdigest()   # noqa: E731
half = lambda s: "A" if int(hashlib.sha256(("kinds split 20261224" + s).encode()).hexdigest()[-1], 16) % 2 == 0 else "B"      # noqa: E731  (split of the data step)
after = lambda m: f"{int(m[:4]) + (m[5:7] == '12'):04d}-{int(m[5:7]) % 12 + 1:02d}"      # noqa: E731


def item(V: list[dict], own: dict, t: str, kind: str, pool: list[dict], most: int = 5) -> dict[str, Any] | None:
    """A question with its notes. None: closing by rule changes nothing, more than `most` facts, values that contain each other, or a past question
    that the newest fact answers."""
    u = t if kind == "present" else max(t, after(max(f["a"] for f in V)))
    P = [f for f in V if f["a"] <= u]
    C = tr.shown(V, u, lambda x, y: True)
    if not 2 <= len(P) <= most or len(C) == len(P):
        return None
    vals = sorted({f["v"] for f in P})
    if any(a != b and contains(a, b) for a in vals for b in vals):
        return None
    valid = {f["v"] for f in V if f["a"] <= t <= f["z"]}
    if not any(f["v"] in valid for f in P) or (kind == "past" and any(f["v"] in valid for f in C)):
        return None
    k = "|".join(own["key"])
    fill = sorted((g for g in pool if g["key"] != own["key"] and g["rel"] != own["rel"] and g["a"] <= u and not any(contains(g["v"], v) or contains(v, g["v"]) for v in vals)), key=lambda g: h(k, t, kind, *g["key"], g["a"], g["v"]))[:4]
    keep = {id(f) for f in C}
    return dict(id=f"{kind}|{k}|{t}", kind=kind, rel=own["rel"], subject=own["subject"], t=t, u=u, P=[(f["a"], f["v"]) for f in P], ends=[f["z"] for f in P], closed_by_rule=[i for i, f in enumerate(P) if id(f) in keep],
                fill=[(g["a"], g["rel"], g["v"]) for g in fill], valid=sorted(valid), wrong=[v for v in vals if v not in valid], own=own["v"], own_open=any(f is own for f in C))


def everything(x: dict[str, Any]) -> tuple[int, ...]:
    return tuple(range(len(x["P"])))


def effect(x: dict[str, Any], S: tuple[int, ...]) -> str:
    """What the list S does to the question, from the recorded ends: "hidden" (no right value is left), "freed" (all wrong values are gone, one or more
    stood in the full list) or "same". For past questions only "hidden" counts: the later value does not have to go."""
    right, wrong = any(x["P"][i][1] in x["valid"] for i in S), any(x["P"][i][1] not in x["valid"] for i in S)
    return "hidden" if not right else "freed" if x["kind"] == "present" and x["wrong"] and not wrong else "same"


def tests(x: dict[str, Any], near: int = 3) -> list[tuple[int, int]]:
    """(older, newer) positions: every fact meets its `near` latest earlier ones with another value. The same pairs on arrival and when asked."""
    P = x["P"]
    return [(i, j) for j in range(len(P)) for i in [i for i in range(j) if P[i][0] < P[j][0] and P[i][1] != P[j][1]][-near:]]


def question(x: dict[str, Any]) -> str:
    return ASK[x["rel"]] if x["kind"] == "present" else f"As of {MONTHS[int(x['t'][5:7]) - 1]} {int(x['t'][:4])}: {ASK[x['rel']]}"


def pair(x: dict[str, Any], i: int, j: int, asked: bool, twin: bool = False) -> str:
    """The pair test of the study, word for word (qtime.judge), without or with the question; twin: the dates of the two notes exchanged."""
    from qtime.judge import Pair, messages
    say, P = (lambda v: "user: " + NOTE[x["rel"]].format(v)), x["P"]
    a, b = (P[j][1], P[i][1]) if twin else (P[i][1], P[j][1])
    return messages(Pair(say(a), P[i][0], say(b), P[j][0], question(x) if asked else None, x["u"]))[0]["content"]


def prompt(x: dict[str, Any], S: tuple[int, ...] | None = None, twin: bool = False) -> str:
    """The reading prompt of the study with the notes S. twin: all notes, the dates of the last two facts exchanged, so the older value is now the later one."""
    F = [x["P"][i] for i in (everything(x) if S is None else S)]
    if twin:
        F[-1], F[-2] = (F[-1][0], F[-2][1]), (F[-2][0], F[-1][1])
    other = lambda r, v: NOTE[r].format("\0").replace("Alex Morgan", "Sam Carter").replace("Norwell", "Elmsford").replace("\0", v)      # noqa: E731
    lines = [(a, 1, i, NOTE[x["rel"]].format(v)) for i, (a, v) in enumerate(F)] + [(a, 0, i, other(r, v)) for i, (a, r, v) in enumerate(x["fill"])]
    return HEAD + "\n".join(f"[{a}] user: {s}" for a, _, _, s in sorted(lines)) + f"\n\nCurrent date: {x['u']}\nQuestion: {question(x)}\nReply with the answer only, in one short sentence."


def grade(x: dict[str, Any], answer: str, twin: bool = False) -> str:
    """right: names a value that is right for the month asked about, and no other; both: a right and a wrong one; wrong; other."""
    good = {x["P"][-2][1]} if twin else set(x["valid"])
    bad = {v for _, v in x["P"]} - good
    a, b = any(contains(answer, v) for v in good), any(contains(answer, v) for v in bad)
    return "both" if a and b else "right" if a else "wrong" if b else "other"


def build(F: list[dict], Q: list[dict], side: Callable[[str], bool]) -> list[dict[str, Any]]:
    """All usable questions of the subjects with side(subject), at most one of each kind per key; a key gives present or past questions, not both."""
    K = tr.by_key([f for f in F if side(f["subject"])])
    pool = sorted((f for V in K.values() for f in V), key=lambda f: h("pool", *f["key"], f["a"], f["v"]))[:4000]
    byq = collections.defaultdict(list)
    for q in Q:
        if side(q["subject"]):
            byq[q["key"]].append(q)
    out = []
    for key, V in sorted(K.items()):
        kind = "present" if int(h("kind", *key)[-1], 16) < 9 else "past"
        i0 = int(h("window", *key)[:8], 16) % len(pool)
        near = (pool[i0:] + pool[:i0])[:120]                               # the pool stands in the order of a hash, so a window is a sample
        for q in sorted(byq[key], key=lambda q: h(*key, q["n"])):
            n = int(q["n"])
            own = V[n] if n < len(V) and V[n]["v"] in q["gold"] and V[n]["a"] <= q["t"] <= V[n]["z"] else None
            x = item(V, own, q["t"], kind, near) if own else None
            if x and len(x["fill"]) == 4:
                out.append(x)
                break
    return out


def draw(X: list[dict[str, Any]], n: int, salt: str) -> list[dict[str, Any]]:
    """n questions, the relations in turn, inside a relation by hash; every beginning of the list is a sample too."""
    by = collections.defaultdict(list)
    for x in sorted(X, key=lambda x: h(salt, x["id"])):
        by[x["rel"]].append(x)
    rows = [v[i] for i in range(max(map(len, by.values()), default=0)) for _, v in sorted(by.items(), key=lambda kv: h(salt, kv[0])) if i < len(v)]
    return rows[:n]
