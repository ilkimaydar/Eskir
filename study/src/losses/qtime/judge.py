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


def kind_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": KIND.format(ask=" ".join(question.split()))}]


def messages(p: Pair) -> list[dict[str, str]]:
    f = dict(old=" ".join(p.old.split()), new=" ".join(p.new.split()), old_day=p.old_day, new_day=p.new_day)
    t = WRITE_TIME.format(**f) if p.ask is None else QUESTION_TIME.format(ask=" ".join(p.ask.split()), asked=p.asked, **f)
    return [{"role": "user", "content": t}]


def prompts_hash() -> str:
    return hashlib.sha256("\0".join((QUESTION_TIME, WRITE_TIME, KIND)).encode()).hexdigest()


class Judge(Protocol):
    name: str

    def score(self, pairs: Sequence[Pair]) -> np.ndarray: ...

    def present(self, questions: Sequence[str]) -> np.ndarray:
        """Log-odds that the question asks only for the present state."""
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


class EngineJudge:
    """Any engine of the harness that returns the log-odds of "yes" against "no" for the first answer token. The
    engine caches every value on disk and counts tokens and seconds."""

    def __init__(self, engine: Any) -> None:
        self.engine, self.name = engine, getattr(engine, "name", "model")

    def score(self, pairs: Sequence[Pair]) -> np.ndarray:
        return np.array(self.engine.log_odds([messages(p) for p in pairs]), np.float64)

    def present(self, questions: Sequence[str]) -> np.ndarray:
        return np.array(self.engine.log_odds([kind_messages(q) for q in questions]), np.float64)
