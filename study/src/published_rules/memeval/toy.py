"""A hand-made dialogue with changing facts, its extracted facts and questions. The right behaviour is obvious."""
from __future__ import annotations

import datetime as dt
from typing import Any

from .schema import Dialogue, Evidence, Question, Session, Turn


def _d(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M")


_S = [
    ("s1", "2024-01-10 09:00", [("user", "Hi! I live in Boston, near the harbor. My sister Mia works as a nurse."),
                                ("assistant", "Nice to meet you! Boston has a lovely harbor.")]),
    ("s2", "2024-02-14 18:30", [("user", "I ran the charity 5K today, my personal best time is 27:12."),
                                ("assistant", "Congratulations on 27:12!")]),
    ("s3", "2024-03-05 12:00", [("user", "Big news: I moved, I live in Denver now. The move was on March 1."),
                                ("assistant", "Welcome to Denver! Try the hiking trails.")]),
    ("s4", "2024-05-20 08:15", [("user", "I baked sourdough bread with a rye starter this morning."),
                                ("assistant", "Rye starters give a deep flavor.")]),
    ("s5", "2024-06-15 20:00", [("user", "Another charity 5K, and my personal best time is now 25:50."),
                                ("assistant", "That is a big step forward.")]),
    ("s6", "2024-09-01 10:00", [("user", "By the way, I live in Austin since August 15, my company opened an office there."),
                                ("assistant", "Austin is great for live music.")]),
    ("s7", "2024-10-12 17:45", [("user", "Mia got a new job, my sister works as a teacher now."),
                                ("assistant", "Good for her!")]),
]


def _f(subject: str, attribute: str, value: str, fact: str, start: str | None, turn: int = 0) -> dict[str, Any]:
    return {"subject": subject, "attribute": attribute, "value": value, "fact": fact, "valid_from": start,
            "valid_to": None, "turn": turn}


FACTS: dict[str, list[dict[str, Any]]] = {
    "s1": [_f("user", "home city", "Boston", "The user lives in Boston near the harbor.", None),
           _f("Mia", "occupation", "nurse", "The user's sister Mia works as a nurse.", None)],
    "s2": [_f("user", "5K personal best time", "27:12", "The user's personal best time in the charity 5K is 27:12.",
              "2024-02-14")],
    "s3": [_f("user", "home city", "Denver", "The user lives in Denver after a move on 2024-03-01.", "2024-03-01")],
    "s4": [_f("user", "baking", "sourdough bread", "The user baked sourdough bread with a rye starter.", "2024-05-20")],
    "s5": [_f("user", "5K personal best time", "25:50", "The user's personal best time in the charity 5K is 25:50.",
              "2024-06-15")],
    "s6": [_f("user", "home city", "Austin", "The user lives in Austin since 2024-08-15.", "2024-08-15")],
    "s7": [_f("Mia", "occupation", "teacher", "The user's sister Mia works as a teacher.", None)],
}


def dialogue() -> Dialogue:
    return Dialogue("toy", tuple(Session(s, _d(t), tuple(Turn(f"{s}#{i}", r, x) for i, (r, x) in enumerate(ts)))
                                 for s, t, ts in _S))


def questions() -> list[Question]:
    def q(i: str, text: str, at: str, gold: str, cur: list[str], old=(), fut=(), ov=(), fv=(), ok: bool = True) -> Question:
        ev = tuple(Evidence(t) for t in cur) + tuple(Evidence(t, "superseded") for t in old) + \
            tuple(Evidence(t, "future") for t in fut)
        return Question(i, "toy", i, "knowledge-update", text, _d(at), gold, answerable=ok, evidence=ev,
                        outdated_values=tuple(ov), future_values=tuple(fv), judge_task="knowledge-update")
    home = "In which city do I live?"
    return [
        q("home-feb", home, "2024-02-01 12:00", "Boston", ["s1#0"], fut=["s3#0", "s6#0"], fv=["Denver", "Austin"]),
        q("home-apr", home, "2024-04-01 12:00", "Denver", ["s3#0"], ["s1#0"], ["s6#0"], ["Boston"], ["Austin"]),
        # on 20 August the move to Austin had happened but was told only on 1 September
        q("home-aug", home, "2024-08-20 12:00", "Denver", ["s3#0"], ["s1#0"], ["s6#0"], ["Boston"], ["Austin"]),
        q("home-now", home, "2024-11-01 12:00", "Austin", ["s6#0"], ["s1#0", "s3#0"], [], ["Boston", "Denver"]),
        q("best-now", "What is my personal best time in the charity 5K?", "2024-11-01 12:00", "25:50", ["s5#0"],
          ["s2#0"], [], ["27:12"]),
        q("mia-now", "What does my sister Mia work as?", "2024-11-01 12:00", "teacher", ["s7#0"], ["s1#0"], [], ["nurse"]),
        q("bread", "Which bread did I bake?", "2024-11-01 12:00", "sourdough", ["s4#0"]),
        q("piano", "Who tuned my piano?", "2024-11-01 12:00", "The conversation does not mention a piano.", [], ok=False),
    ]
