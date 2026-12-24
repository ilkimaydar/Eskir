"""Data model of the evaluation harness: dialogues, questions with evidence roles, and retrieved memories.

Two times are kept apart. `Session.when` is the time a statement was made (known from then on). `valid_from` and
`valid_to` of a memory bound the period in which its content holds. A question has `asked_at`, the moment at which it is
asked: the clock of every method and the "current date" of the reader. Most questions ask about that moment. A question that
looks back names an earlier time, `about`; the evidence roles below refer to it, and only filters that are given a date use it.

Evidence roles (they decide the error classes in scoring.py, nothing is guessed from the model's text alone):
  current     the statement that gives the right answer for the time asked about (`about`, else `asked_at`)
  superseded  an earlier statement on the same matter that no longer held at that time
  future      a statement on the same matter that was made, or became true, after that time
  other       a statement on the same matter about another person
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

ROLES = ("current", "superseded", "future", "other")


@dataclass(frozen=True)
class Turn:
    tid: str                      # unique inside its dialogue
    speaker: str                  # "user", "assistant" or a name
    text: str


@dataclass(frozen=True)
class Session:
    sid: str
    when: dt.datetime
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class Dialogue:
    did: str
    sessions: tuple[Session, ...]      # chronological
    speakers: tuple[str, ...] = ("user", "assistant")

    def upto(self, t: dt.datetime | None) -> tuple[Session, ...]:
        return self.sessions if t is None else tuple(s for s in self.sessions if s.when <= t)


@dataclass(frozen=True)
class Evidence:
    tid: str
    role: str = "current"

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown evidence role {self.role}")


@dataclass(frozen=True)
class Question:
    qid: str
    did: str                                   # the dialogue whose memory is searched
    cluster: str                               # resampling unit of the statistics
    qtype: str
    text: str
    asked_at: dt.datetime
    gold: str
    gold_aliases: tuple[str, ...] = ()
    answerable: bool = True
    evidence: tuple[Evidence, ...] = ()
    outdated_values: tuple[str, ...] = ()      # values that held earlier and no longer at asked_at
    future_values: tuple[str, ...] = ()        # values that were stated, or began to hold, only after asked_at
    other_values: tuple[str, ...] = ()         # values that belong to another person
    judge_task: str = "single-session-user"    # which published LongMemEval judge prompt applies
    flags: tuple[str, ...] = ()                # e.g. "gold_error", "reported"
    about: dt.datetime | None = None           # the earlier time that the question asks about, if it names one

    @property
    def at(self) -> dt.datetime:
        """The time asked about."""
        return self.about or self.asked_at

    def ids(self, role: str) -> tuple[str, ...]:
        return tuple(e.tid for e in self.evidence if e.role == role)


@dataclass
class Memory:
    """One stored memory, as a method returns it. Open ends are None."""
    mid: str
    text: str
    said_at: dt.datetime
    speaker: str = ""
    tids: tuple[str, ...] = ()                 # turns it was made from (provenance; used by scoring only)
    valid_from: dt.datetime | None = None
    valid_to: dt.datetime | None = None
    known_to: dt.datetime | None = None        # time at which the store stopped believing it
    show: str = "said"                         # "said": print the date of the statement; "interval": print validity; "minute": date and time
    score: float = 0.0
    fact: dict[str, Any] = field(default_factory=dict)      # subject, attribute, value of an extracted fact


# ---------------------------------------------------------------------------------------------------- JSON lines
def _iso(x: Any) -> Any:
    return x.isoformat(sep=" ", timespec="minutes") if isinstance(x, dt.datetime) else x


def parse_time(s: str) -> dt.datetime:
    """ISO text with a space or a T, with or without a time of day."""
    s = s.strip().replace("T", " ")
    return dt.datetime.fromisoformat(s if len(s) > 10 else s + " 00:00")


def dialogue_to_json(d: Dialogue) -> dict[str, Any]:
    return {"did": d.did, "speakers": list(d.speakers),
            "sessions": [{"sid": s.sid, "when": _iso(s.when),
                          "turns": [[t.tid, t.speaker, t.text] for t in s.turns]} for s in d.sessions]}


def dialogue_from_json(o: dict[str, Any]) -> Dialogue:
    ss = [Session(s["sid"], parse_time(s["when"]), tuple(Turn(*t) for t in s["turns"])) for s in o["sessions"]]
    ss.sort(key=lambda s: s.when)            # stable: equal times keep their order
    return Dialogue(o["did"], tuple(ss), tuple(o.get("speakers", ("user", "assistant"))))


def question_to_json(q: Question) -> dict[str, Any]:
    o = asdict(q)
    o["asked_at"], o["about"] = _iso(q.asked_at), _iso(q.about)
    o["evidence"] = [[e.tid, e.role] for e in q.evidence]
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in o.items()}


def question_from_json(o: dict[str, Any]) -> Question:
    o = dict(o)
    o["asked_at"] = parse_time(o["asked_at"])
    o["about"] = parse_time(o["about"]) if o.get("about") else None
    o["evidence"] = tuple(Evidence(*e) if not isinstance(e, dict) else Evidence(**e) for e in o.get("evidence", ()))
    for k in ("gold_aliases", "outdated_values", "future_values", "other_values", "flags"):
        o[k] = tuple(str(v) for v in o.get(k, ()))
    o["gold"] = str(o["gold"])
    return Question(**o)


def dump_jsonl(rows: Iterable[dict[str, Any]], path: str) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def check(dialogues: dict[str, Dialogue], questions: Iterable[Question], lists: bool = False, earlier: bool = False) -> dict[str, int]:
    """Structural checks of a loaded data set; raises on an error, returns counts. With lists=True an outdated statement
    may be later than every valid one, as in a set whose answers are lists of items: an item was added last and then
    deleted. Such questions are counted ("superseded_last") and not refused. With earlier=True a question may ask for the first
    value without naming a day ("originally"): its later statement was made before the question ("asks_earlier")."""
    n: dict[str, int] = {"dialogues": len(dialogues), "questions": 0, "answerable": 0, "with_superseded": 0,
                         "with_future": 0, "with_other": 0, "superseded_last": 0}
    tids = {d: {t.tid: s.when for s in x.sessions for t in s.turns} for d, x in dialogues.items()}
    for d, x in dialogues.items():
        if len(tids[d]) != sum(len(s.turns) for s in x.sessions):
            raise ValueError(f"turn ids of dialogue {d} are not unique")
        if any(a.when > b.when for a, b in zip(x.sessions, x.sessions[1:])):
            raise ValueError(f"sessions of dialogue {d} are not in time order")
    seen: set[str] = set()
    for q in questions:
        if q.qid in seen:
            raise ValueError(f"question id {q.qid} occurs twice")
        seen.add(q.qid)
        if q.did not in dialogues:
            raise ValueError(f"question {q.qid} names an unknown dialogue")
        for e in q.evidence:
            if e.tid not in tids[q.did]:
                raise ValueError(f"question {q.qid}: evidence {e.tid} is not a turn of its dialogue")
            if e.role in ("current", "superseded") and tids[q.did][e.tid] > q.at:
                raise ValueError(f"question {q.qid}: {e.role} evidence {e.tid} was said after the question")
            if e.role == "future" and tids[q.did][e.tid] <= q.at:
                if not (earlier and q.about is None and all(tids[q.did][t] <= tids[q.did][e.tid] for t in q.ids("current"))):
                    raise ValueError(f"question {q.qid}: future evidence {e.tid} was said before the question")
                n["asks_earlier"] = n.get("asks_earlier", 0) + 1
        if q.about is not None and q.about > q.asked_at:
            raise ValueError(f"question {q.qid} asks about a time after it is asked")
        old, cur = ([tids[q.did][t] for t in q.ids(r)] for r in ("superseded", "current"))
        if old and cur and min(old) > max(cur):
            n["superseded_last"] += 1
            if not lists:
                raise ValueError(f"question {q.qid}: the superseded statement is later than the current one")
        n["questions"] += 1
        n["answerable"] += q.answerable
        for role, key in (("superseded", "with_superseded"), ("future", "with_future"), ("other", "with_other")):
            n[key] += bool(q.ids(role))
    return n
