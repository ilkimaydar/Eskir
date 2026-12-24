"""Real facts with known ends: may a store close the older fact when the next one begins, and can a model tell?

Source: the Wikidata facts of TempReason (ten relations, month of begin and end). A pair is a fact and the next fact of the same
subject and relation that begins in a later month and states another value. The store sees two sentences and two beginnings,
never an end. Truth: the older fact was `still true` if its last month lies after the month in which the newer one began.
The subject's name is replaced, so that a model cannot look a career up; the values stay, because the kind of value (a club, a
national team) is what a reader of the notes would use.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

import numpy as np

from .judge import ONE_VALUE, Judge, Pair

# relation -> name, pattern of the source, the sentence that a model reads, two values at once by definition (KINDS.md)
RELATIONS: dict[str, tuple[str, str, str, bool]] = {
    "P35": ("head of state", r"^(.+?) is the head of the state of .+$", "{} is the head of state of Norwell.", False),
    "P127": ("owner", r"^.+ is owned by (.+)$", "Norwell House is owned by {}.", False),
    "P69": ("school", r"^.+? attended (.+)$", "Alex Morgan attends {}.", True),
    "P6": ("head of government", r"^(.+?) is the head of the government of .+$", "{} is the head of the government of Norwell.", False),
    "P488": ("chair", r"^(.+?) is the chair of .+$", "{} is the chair of the Norwell Society.", False),
    "P286": ("coach", r"^(.+?) is the head coach of .+$", "{} is the head coach of the Norwell team.", False),
    "P102": ("party", r"^.+? is a member of the (.+)$", "Alex Morgan is a member of the {}.", True),
    "P108": ("employer", r"^.+? works for (.+)$", "Alex Morgan works for {}.", True),
    "P54": ("sports team", r"^.+? plays for (.+)$", "Alex Morgan plays for {}.", True),
    "P39": ("position held", r"^.+? holds the position of (.+)$", "Alex Morgan holds the position of {}.", True),
}


@dataclass(frozen=True)
class FactPair:
    subject: str
    relation: str
    old: str                                              # the two values
    new: str
    old_from: str                                         # YYYY-MM
    new_from: str
    truth: str                                            # still true, exact, ended before

    @property
    def pid(self) -> str:
        return hashlib.sha256("|".join((self.subject, self.relation, self.old, self.old_from, self.new, self.new_from)).encode()).hexdigest()[:16]

    def notes(self) -> Pair:
        t = RELATIONS[self.relation][2]
        return Pair("user: " + t.format(self.old), self.old_from, "user: " + t.format(self.new), self.new_from)


def half(subject: str) -> str:
    """The split of PLAN_KINDS.md: A for looking and choosing, B for the test."""
    return "A" if int(hashlib.sha256(("kinds split 20261224" + subject).encode()).hexdigest()[-1], 16) % 2 == 0 else "B"


def value_of(relation: str, sentence: str) -> str | None:
    m = re.match(RELATIONS[relation][1], sentence.strip())
    return m.group(1).strip() if m else None


def fact_pairs(facts: Iterable[tuple[str, str, str, str, str]]) -> tuple[list[FactPair], int]:
    """From (subject, relation, sentence, begin, end) to pairs; second value: sentences that do not follow their pattern."""
    by: dict[tuple[str, str], list[tuple[str, str, str]]] = defaultdict(list)
    odd = 0
    for s, r, text, b, e in facts:
        v = value_of(r, text)
        if v is None:
            odd += 1
        else:
            by[s, r].append((b, e, v))
    out = []
    for (s, r), v in by.items():
        v.sort()
        for i, (b, e, x) in enumerate(v):
            nxt = next((y for y in v[i + 1:] if y[0] > b and y[2] != x), None)
            if nxt is not None:
                out.append(FactPair(s, r, x, nxt[2], b, nxt[0], "still true" if e > nxt[0] else "exact" if e == nxt[0] else "ended before"))
    return out, odd


def sample(pairs: Sequence[FactPair], still: int, ended: int, seed: str = "facts 20261224") -> tuple[list[FactPair], dict[str, float]]:
    """At most `still` pairs per relation whose older fact went on and at most `ended` others, in an order by hash in which every
    beginning is a sample too. Second value: weight of every pair (pairs of its relation and truth per drawn pair)."""
    groups: dict[tuple[str, bool], list[FactPair]] = defaultdict(list)
    for p in {p.pid: p for p in pairs}.values():
        groups[p.relation, p.truth == "still true"].append(p)
    take: list[tuple[float, FactPair]] = []
    weight = {}
    for (_, on), v in groups.items():
        v.sort(key=lambda p: hashlib.sha256((seed + p.pid).encode()).hexdigest())
        n = min(len(v), still if on else ended)
        take += [((i + 0.5) / n, p) for i, p in enumerate(v[:n])]
        weight.update({p.pid: len(v) / n for p in v[:n]})
    return [p for _, p in sorted(take, key=lambda x: (x[0], x[1].pid))], weight


Read = tuple[Any, ...]                                    # log-odds of "outdated", letter of the kind, log-odds of "the end is stated" (if asked)


def read(pairs: Sequence[FactPair], judge: Judge, over: bool = False) -> dict[str, Read]:
    """The pair test on arrival, the letter of the kind of fact and, with `over`, the test for a stated end, for every pair."""
    if not pairs:
        return {}
    notes = [p.notes() for p in pairs]
    got = [[round(float(z), 3) for z in judge.score(notes)], judge.fact_kinds(notes)] + ([[round(float(z), 3) for z in judge.over(notes)]] if over else [])
    return {p.pid: x for p, x in zip(pairs, zip(*got))}


Rule = Callable[[FactPair], bool]


def rules(got: Mapping[str, Read], safe: Collection[str] = ONE_VALUE) -> dict[str, Rule]:
    """The last rule is design E: marked, and the kind has one value at a time or the newer note states the end."""
    out: dict[str, Rule] = {
        "close always": lambda p: True,
        "definition: one value at a time": lambda p: not RELATIONS[p.relation][3],
        "model: outdated": lambda p: got[p.pid][0] > 0,
        "model: kind is safe": lambda p: got[p.pid][1] in safe,
        "model: outdated and kind is safe": lambda p: got[p.pid][0] > 0 and got[p.pid][1] in safe}
    if all(len(x) > 2 for x in got.values()):
        out["model: outdated, and kind is safe or the end is stated"] = lambda p: got[p.pid][0] > 0 and (got[p.pid][1] in safe or got[p.pid][2] > 0)
    return out


def closings(pairs: Sequence[FactPair], close: Rule, weight: Mapping[str, float], n_boot: int = 10000, seed: int = 20261224) -> dict[str, Any]:
    """`wrong`: share of the closings whose older fact was still true. `kept`: share of the right closings of "close always" that
    the rule makes too. Intervals: subjects resampled."""
    subj = sorted({p.subject for p in pairs})
    at = {s: i for i, s in enumerate(subj)}
    t = np.zeros((len(subj), 4))                                                   # wrong and right closings made, and possible ones
    for p in pairs:
        w, on, c = weight[p.pid], p.truth == "still true", close(p)
        t[at[p.subject]] += (w * (c and on), w * (c and not on), w * on, w * (not on))
    f = lambda x: (x[..., 0] / np.maximum(x[..., 0] + x[..., 1], 1e-12), x[..., 1] / np.maximum(x[..., 3], 1e-12))  # noqa: E731
    one = f(t.sum(0))
    rng = np.random.default_rng(seed)
    boot = np.array([t[rng.integers(0, len(subj), len(subj))].sum(0) for _ in range(n_boot)])
    ci = [[round(float(np.quantile(x, u)), 4) for u in (0.025, 0.975)] for x in f(boot)]
    return {"pairs": len(pairs), "wrong": round(float(one[0]), 4), "wrong ci": ci[0], "kept": round(float(one[1]), 4), "kept ci": ci[1], "closed": round(float((t[:, 0] + t[:, 1]).sum() / t[:, 2:].sum()), 4)}


def separation(pairs: Sequence[FactPair], got: Mapping[str, Read], n_boot: int = 2000, seed: int = 20261224) -> dict[str, Any] | None:
    """Inside one kind: probability that the model finds an ended fact more outdated than one that went on (ties count half).
    0.5: the two notes do not tell it. Subjects resampled."""
    a = [(p.subject, got[p.pid][0]) for p in pairs if p.truth != "still true"]
    b = [(p.subject, got[p.pid][0]) for p in pairs if p.truth == "still true"]
    if len(a) < 10 or len(b) < 10:
        return None
    x, y = np.array([v for _, v in a]), np.array([v for _, v in b])
    win = (x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :])
    subj = sorted({s for s, _ in a + b})
    at = {s: i for i, s in enumerate(subj)}
    ia, ib = np.array([at[s] for s, _ in a]), np.array([at[s] for s, _ in b])
    rng, out = np.random.default_rng(seed), []
    for _ in range(n_boot):
        m = np.bincount(rng.integers(0, len(subj), len(subj)), minlength=len(subj)).astype(float)
        wa, wb = m[ia], m[ib]
        if wa.sum() and wb.sum():
            out.append(float(wa @ win @ wb / (wa.sum() * wb.sum())))
    return {"ended": len(a), "went on": len(b), "auc": round(float(win.mean()), 4), "ci": [round(float(np.quantile(out, u)), 4) for u in (0.025, 0.975)]}
