"""One small open model compares two dated statements and answers yes or no; the score is the log-odds of "yes".

The two prompts are identical except for the question: `ask=None` gives the test that a store makes when a statement
arrives. The instruction stands first, then the question, the older note and the newer note, so that an engine that keeps
the common beginning of successive prompts reads only the newer note again.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class Pair:
    old: str
    old_day: str
    new: str
    new_day: str
    ask: str | None = None
    asked: str = ""


QUESTION_TIME = """You check notes from past conversations with one person. You get a question, an older note and a newer note.
The older note is outdated for the question if both notes state a value for exactly the thing the question asks about, and the newer note replaces the older value. It is not outdated if the notes are about different things or different events, if both can be true at the same time, or if the question asks about the past, about a change, or needs both notes (a sum, a list, a comparison, an order).

Question (asked on {asked}): {ask}
Older note ({old_day}): {old}
Newer note ({new_day}): {new}

Is the older note outdated for this question? Answer yes or no."""

WRITE_TIME = """You check notes from past conversations with one person. You get an older note and a newer note.
The older note is outdated if both notes state a value for exactly the same thing, and the newer note replaces the older value. It is not outdated if the notes are about different things or different events, or if both can be true at the same time.

Older note ({old_day}): {old}
Newer note ({new_day}): {new}

Is the older note outdated? Answer yes or no."""


KIND = """You get a question that a person asks an assistant who keeps dated notes from past conversations.
Answer yes if the question asks only how one thing is now, so that the newest note about it is enough. Answer no if it asks about the past, about a change, an order or a number of times, or if it needs several notes (a sum, a list, a comparison).

Question: {ask}

Is the newest note about it enough? Answer yes or no."""


# The closed list of kinds of facts (kinds.json, version 1): letter, name, definition, two values at once?
FACT_KINDS = (
    ("A", "home or place", "where a person lives or stays, or where a thing is kept", False),
    ("B", "fixed personal data", "name, birthday, age, height, origin, phone number, address of a person", False),
    ("C", "price or budget", "a price, cost, budget, income or other sum of money", False),
    ("D", "plan, date or goal", "when, where or how something planned will take place; a decision, deadline, goal or limit", False),
    ("E", "routine", "how often, at what time or how long something is done regularly", False),
    ("F", "running total or progress", "how much, how many or how long so far, or whether something is done; it only grows", False),
    ("G", "count or level at present", "how many there are or how high something is right now; it can go up and down", False),
    ("H", "setting or property", "how a device, program, recipe, room or rule is set up; version, size, colour", False),
    ("I", "work or study", "employer, position, school, course or membership of a person", True),
    ("J", "person or relation", "who is somebody's partner, friend, doctor, teacher or teammate; marital status", True),
    ("K", "preference or thing used", "what a person likes, chooses, owns or uses: hobby, brand, diet, app, car, current project", True),
    ("L", "result or event", "one of a series, true for its own date: a score, record, measurement, purchase or trip", True),
)
ONE_VALUE = frozenset(x for x, _, _, several in FACT_KINDS if not several)
FACT_KIND = """You get an older note and a newer note from past conversations with one person. Both notes are about the same thing. Of which kind is the fact that they state about this thing?

{kinds}

Older note ({old_day}): {old}
Newer note ({new_day}): {new}

Answer with one letter from A to L."""


def fact_kind_messages(p: "Pair") -> list[dict[str, str]]:
    ks = "\n".join(f"{a} {name}: {text}" for a, name, text, _ in FACT_KINDS)
    return [{"role": "user", "content": FACT_KIND.format(kinds=ks, old=" ".join(p.old.split()), new=" ".join(p.new.split()), old_day=p.old_day, new_day=p.new_day)}]


OVER = """You get an older note and a newer note from past conversations with one person. Both notes are about the same thing.
Does the newer note itself say, or make clear by its wording, that what the older note states is over or was a mistake? A newer note that only states something else of the same kind is not enough.

Older note ({old_day}): {old}
Newer note ({new_day}): {new}

Answer yes or no."""


def over_messages(p: "Pair") -> list[dict[str, str]]:
    return [{"role": "user", "content": OVER.format(old=" ".join(p.old.split()), new=" ".join(p.new.split()), old_day=p.old_day, new_day=p.new_day)}]


def letter(answer: str) -> str:
    """The first single letter from A to L in an answer, or "?"."""
    m = re.search(r"\b([A-L])\b", answer.rsplit("</think>", 1)[-1])
    return m.group(1) if m else "?"


def kind_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": KIND.format(ask=" ".join(question.split()))}]


def messages(p: Pair) -> list[dict[str, str]]:
    f = dict(old=" ".join(p.old.split()), new=" ".join(p.new.split()), old_day=p.old_day, new_day=p.new_day)
    t = WRITE_TIME.format(**f) if p.ask is None else QUESTION_TIME.format(ask=" ".join(p.ask.split()), asked=p.asked, **f)
    return [{"role": "user", "content": t}]


def prompts_hash() -> str:
    return hashlib.sha256("\0".join((QUESTION_TIME, WRITE_TIME, KIND, FACT_KIND, OVER, repr(FACT_KINDS))).encode()).hexdigest()


class Judge(Protocol):
    name: str

    def score(self, pairs: Sequence[Pair]) -> np.ndarray: ...

    def present(self, questions: Sequence[str]) -> np.ndarray:
        """Log-odds that the question asks only for the present state."""
        ...

    def fact_kinds(self, pairs: Sequence[Pair]) -> list[str]:
        """The letter of the kind of fact that two notes state."""
        ...

    def over(self, pairs: Sequence[Pair]) -> np.ndarray:
        """Log-odds that the newer note states the end of the older fact."""
        ...


class StubJudge:
    """No model: yes if the notes share words and differ in a number or name. Only for tests of the pipeline."""

    name = "stub"

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        from .rules import differ, keeps_all
        out = []
        for p in pairs:
            a, b = (set(re.findall(r"[a-z]{4,}", t.lower())) for t in (p.old, p.new))
            v = 8.0 * len(a & b) / max(1, min(len(a), len(b))) - 3.0
            if not differ(p.old, p.new) or (p.ask and keeps_all(p.ask)):
                v = -6.0
            out.append(v)
        return np.array(out, np.float64)

    def present(self, questions: Sequence[str]) -> np.ndarray:
        from .rules import keeps_all
        return np.array([-2.0 if keeps_all(q) else 2.0 for q in questions])

    def fact_kinds(self, pairs: Sequence[Pair]) -> list[str]:
        from .rules import values
        return ["G" if values(p.new)[0] else "I" for p in pairs]

    def over(self, pairs: Sequence[Pair]) -> np.ndarray:
        return np.array([2.0 if "moved" in p.new or "left" in p.new else -2.0 for p in pairs])


class EngineJudge:
    """Any engine of the harness that returns the log-odds of "yes" against "no" for the first answer token. The
    engine caches every value on disk and counts tokens and seconds."""

    def __init__(self, engine: Any) -> None:
        self.engine, self.name = engine, getattr(engine, "name", "model")

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        return np.array(self.engine.log_odds([messages(p) for p in pairs]), np.float64)

    def present(self, questions: Sequence[str]) -> np.ndarray:
        return np.array(self.engine.log_odds([kind_messages(q) for q in questions]), np.float64)

    def fact_kinds(self, pairs: Sequence[Pair]) -> list[str]:
        return [letter(r) for r in self.engine.chat([fact_kind_messages(p) for p in pairs], max_new=4)]

    def over(self, pairs: Sequence[Pair]) -> np.ndarray:
        return np.array(self.engine.log_odds([over_messages(p) for p in pairs]), np.float64)
