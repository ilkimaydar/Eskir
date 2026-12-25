"""MEM-52: the same notes of a question in four forms. "sorted" is the prompt of MEM-51 word for word."""
import hashlib
import facts_read as X

MAIN = ("sorted", "random", "no dates")
FORMS = (*MAIN, "newest first")
SAYS = "Each line is one memory and starts with the date on which it was said. The lines are in order of time; a later statement can replace an earlier one."
HEADS = {"sorted": SAYS, "random": SAYS.replace("in order of time;", "in no particular order;"), "no dates": SAYS.replace(" and starts with the date on which it was said", ""), "newest first": SAYS.replace("in order of time;", "in order of time, the newest first;")}
assert X.HEAD.count(SAYS) == 1 and len(set(HEADS.values())) == 4


def lines(x, form):
    """(date, 1 for a note on the subject, text), in the order of the form"""
    other = lambda r, v: X.NOTE[r].format("\0").replace("Alex Morgan", "Sam Carter").replace("Norwell", "Elmsford").replace("\0", v)      # noqa: E731  (as in facts_read.prompt)
    L = sorted([(a, 1, i, X.NOTE[x["rel"]].format(v)) for i, (a, v) in enumerate(x["P"])] + [(a, 0, i, other(r, v)) for i, (a, r, v) in enumerate(x["fill"])])
    if form == "random":
        L = sorted(L, key=lambda t: hashlib.sha256(f"order 20261225|{x['id']}|{t[1]}|{t[2]}".encode()).hexdigest())
    if form == "newest first":
        L = L[::-1]
    return L


def last_value(x, form):
    """value of the last line that speaks of the subject"""
    return x["P"][[t[2] for t in lines(x, form) if t[1]][-1]][1]


def prompt(x, form):
    body = "\n".join((f"user: {s}" if form == "no dates" else f"[{a}] user: {s}") for a, _, _, s in lines(x, form))
    p = X.HEAD.replace(SAYS, HEADS[form]) + body + f"\n\nCurrent date: {x['u']}\nQuestion: {X.question(x)}\nReply with the answer only, in one short sentence."
    assert form != "sorted" or p == X.prompt(x), x["id"]
    return p


def turn(items):
    """two questions about the present, then one about the past, each kind in the order of the draw of MEM-51"""
    a, b = ([x for x in items if x["kind"] == k] for k in ("present", "past"))
    out = []
    while a or b:
        out.append(a[:2] + b[:1])
        a, b = a[2:], b[1:]
    return out
