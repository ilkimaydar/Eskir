"""The question sets of the study. Every set is brought into one form: dialogues, questions, and for every question its kind:
now    about a changed pair, wants the newer value: the older note misleads
past   about a changed pair, needs the older note (an earlier state, a change, an old value that holds again)
other  needs notes that nothing replaced
Answers are scored without a judge: the set keeps only questions whose right value can be matched.
"""
from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from memeval.datasets import from_bundle
from memeval.schema import Dialogue, Evidence, Question, Session, Turn
from memeval.scoring import contains
from memeval.text import words

from .items import from_beam, order_by_hash, value_words
from .study import kind_of, past_version


def says_value(q: Question, response: str) -> bool:
    r = response.rsplit("</think>", 1)[-1]
    return any(contains(r, v) for v in (q.gold_aliases or (q.gold,)))


def says_other_value(q: Question, response: str) -> bool:
    """The answer names the other value of the changed pair: the outdated one, or for a question about the past the later one."""
    r = response.rsplit("</think>", 1)[-1]
    return any(contains(r, v) for v in (q.outdated_values or q.future_values))


@dataclass
class TestSet:
    __test__ = False                                     # not a test class for pytest
    name: str
    D: dict[str, Dialogue]
    Q: list[Question]
    kind: dict[str, str]
    made: set[str] = field(default_factory=set)          # questions that we made from the pairs of the source by a fixed rule
    speakers: tuple[str, ...] | None = ("user",)
    unit: str = "question"                               # what is resampled
    right: Callable[[Question, str], bool] = says_value

    def counts(self) -> dict[str, Any]:
        return {"questions": len(self.Q), **dict(Counter(self.kind.values())), "made by us": len(self.made), "dialogues": len({q.did for q in self.Q}), "clusters": len({q.cluster for q in self.Q}), "resampled": self.unit}


_NUM = r"(?:\d+(?:[.,]\d+)?|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|few|several|couple of|half an?)"
_SPAN = re.compile(rf"\b{_NUM}(?: and a half)?(?: (?:full|whole|more))?[ -](?:day|week|month|year)s?\b", re.I)
_OLD = re.compile(rf"\b{_NUM}[ -]?(?:yo|years?[ -]old)\b", re.I)
_LONG = re.compile(r"\bhow long\b|\bhow much time\b|\bhow many (?:\w+ )?(?:days|weeks|months|years)\b(?! (?:a|per|each|every|in a) )", re.I)
_AGE = re.compile(r"\bhow old\b|\bages?\b|\baged\b", re.I)


def grows_with_calendar(text: str, values: Iterable[str]) -> bool:
    """The value of the older note is no right answer for a later day, because it counts days, weeks, months or years: "I have had my cat for 6 months" (the second program, T2).
    Decided from the question and the values of the source, without any answer: an age, or a question for a length of time whose value is a span of days to years or a bare number."""
    v = [str(x) for x in values]
    return bool(_AGE.search(text) or any(_OLD.search(x) for x in v) or (_LONG.search(text) and any(_SPAN.search(x) or re.fullmatch(rf"\s*{_NUM}\s*", x, re.I) for x in v)))


def _with_past(Q: Sequence[Question], D: Mapping[str, Dialogue]) -> list[Question]:
    return [p for q in Q for p in [past_version(q, D[q.did])] if p is not None]


def _literal(q: Question, d: Dialogue, most: int = 8) -> bool:
    """The right value is short and stands word for word in a labelled turn, so that matching it is fair."""
    text = {t.tid: t.text for s in d.sessions for t in s.turns}
    vals = q.gold_aliases or (q.gold,)
    return bool(q.ids("current")) and any(0 < len(v.split()) <= most and any(contains(text.get(i, ""), v) for i in q.ids("current")) for v in vals)


def longmemeval_set(D: dict[str, Dialogue], Q: Sequence[Question], label_kinds: Mapping[str, str]) -> TestSet:
    """`label_kinds`: question -> current, previous, derived or none (label file of the harness). "derived" questions need both
    values of a changed pair."""
    kind, use = {}, []
    for q in Q:
        k = {"present": "now", "past": "past", "other": "other"}.get(kind_of(q))
        if k == "other" and label_kinds.get(q.qid) == "derived":
            k = "past"
        if k in ("now", "past") or (k == "other" and _literal(q, D[q.did])):
            kind[q.qid] = k
            use.append(q)
    made = _with_past([q for q in use if kind[q.qid] == "now"], D)
    kind.update({q.qid: "past" for q in made})
    return TestSet("LongMemEval-S", {q.did: D[q.did] for q in use}, [*use, *made], kind, {q.qid for q in made})


_ASKS_NUMBER = re.compile(r"^(?:how (?:many|much|long|often|old|far)|when|what (?:time|date|percentage|number|share|score|rate|budget|price)|"
                          r"what(?: is|'s| was) (?:the|my) .*\b(?:percentage|rate|number|count|budget|cost|price|deadline|date|score|target|size|limit|time|quota|goal)\b)", re.I)


def _spelled(text: str, value: str) -> tuple[str, ...]:
    """The ways in which a number is written in a text (1,200 or 1200), and its plain form."""
    return tuple(dict.fromkeys([m for m in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text) if value_words(m) == {value}] + [value]))


def beam_set(bundles: Iterable[Mapping[str, Any]]) -> TestSet:
    """Update questions whose answer is one number (now) and questions about single facts with one number (other). User messages
    only. The source gives no date inside a day; the order of the notes shows which one is newer."""
    D: dict[str, Dialogue] = {}
    Q: list[Question] = []
    kind = {}
    for b in bundles:
        items = {it.iid: it for it in from_beam(b)}
        d, qs = from_bundle(dict(b))
        for q in qs:
            gold = sorted(value_words(q.gold) - value_words(q.text))
            text = {t.tid: t.text for s in d[q.did].sessions for t in s.turns if t.speaker == "user"}
            if len(gold) != 1 or not gold[0][:1].isdigit() or q.flags:
                continue
            here = " ".join(text.get(i, "") for i in q.ids("current"))
            if gold[0] not in value_words(here):
                continue
            q = replace(q, gold_aliases=_spelled(here, gold[0]))
            if q.qid in items:
                it = items[q.qid]
                old = " ".join(text.get(i, "") for i in q.ids("superseded"))
                q = replace(q, outdated_values=tuple(v for x in it.old if x[:1].isdigit() for v in _spelled(old, x)))
                if q.outdated_values:
                    kind[q.qid] = "now"
            elif q.qtype == "information_extraction" and _ASKS_NUMBER.search(q.text) and not q.ids("superseded") and all(i in text for i in q.ids("current")):
                kind[q.qid] = "other"
            if q.qid in kind:
                Q.append(q)
                D[q.did] = d[q.did]
    return TestSet("BEAM", D, Q, kind, unit="dialogue", right=lambda q, r: value_words(q.gold_aliases[-1]) <= value_words(r.rsplit("</think>", 1)[-1]))


def membench_set(bundle: Mapping[str, Any], n: int | None = None) -> TestSet:
    """Corrections inside a session, asked openly (without the options). `bundle` from parse_membench(..., gold="value")."""
    D, Q = from_bundle(dict(bundle))
    Q = [q for q in Q if q.ids("superseded") and q.outdated_values and _literal(q, D[q.did]) and not any(contains(v, q.gold) or contains(q.gold, v) for v in q.outdated_values)]
    Q = order_by_hash(Q, lambda q: q.qid, "membench set")[:n]
    return TestSet("MemBench", {q.did: D[q.did] for q in Q}, Q, {q.qid: "now" for q in Q})


def memora_set(bundle: Mapping[str, Any], as_of: Callable[[Mapping[str, Any], str], list[dict[str, Any]]]) -> TestSet:
    """Goals and spending limits with one value at a time, from the operation log. now and other: asked on a day inside an
    interval, on the log up to that day, with and without an older value; past: asked at the end for a day in an earlier
    interval. Memora's own questions need a judge and are not used here."""
    D, now = from_bundle({**bundle, "questions": as_of(bundle, "asked then")})
    _, back = from_bundle({**bundle, "questions": as_of(bundle, "look back")})
    now = [replace(q, evidence=tuple(e for e in q.evidence if e.role != "future"), future_values=()) for q in now]
    past = [q for q in back if q.qtype == "as-of, past"]
    who = {"user_agent": "user", "ai_agent": "assistant"}                    # the source's names of the two speakers
    D = {i: replace(d, speakers=("user", "assistant"), sessions=tuple(replace(x, turns=tuple(replace(t, speaker=who.get(t.speaker, t.speaker)) for t in x.turns)) for x in d.sessions)) for i, d in D.items()}
    kind = {q.qid: "now" if q.outdated_values else "other" for q in now} | {q.qid: "past" for q in past}
    return TestSet("Memora", D, [*now, *past], kind, unit="person")


def validmem_set(bundle: Mapping[str, Any], fill: int = 15) -> TestSet:
    """Every case is a store of its own: its two to five notes and `fill` notes of other cases that share no content word with
    the case (its authors add 15 random ones). Cases in which nothing holds any more are left out: no value to match."""
    pool = [(s["turns"][0]["text"], s["when"], s["sid"]) for d in bundle["dialogues"] for s in d["sessions"]]
    B = {d["did"]: d for d in bundle["dialogues"]}
    D, Q, kind, made = {}, [], {}, set()
    for x in bundle["questions"]:
        roles = {r for _, r in x["evidence"]}
        if not x["answerable"] or "current" not in roles:
            continue
        ss = [Session(s["sid"], dt.datetime.fromisoformat(s["when"]), tuple(Turn(t["tid"], t["speaker"], t["text"]) for t in s["turns"])) for s in B[x["did"]]["sessions"]]
        text = {t.tid: t.text for s in ss for t in s.turns}
        used, own = set(words(" ".join([x["text"], x["gold"], *text.values()]))), {s.sid for s in ss}
        n = 0
        for t, w, sid in order_by_hash(pool, lambda p: x["qid"] + p[2] + p[1], "validmem fill"):
            if n < fill and sid not in own and w[:10] <= x["asked_at"][:10] and not used & set(words(t)):
                ss.append(Session(f"f{n:02d}", dt.datetime.fromisoformat(w), (Turn(f"f{n:02d}:{sid}", "user", t),)))
                n += 1
        d = Dialogue(x["did"], tuple(sorted(ss, key=lambda s: s.when)))
        old = [i for i, r in x["evidence"] if r == "superseded"]
        vals = tuple(v for v in x["wrong_answers"] if any(contains(text[i], v) for i in old))
        later = tuple(i for i in (*x["later_statements"], *x["lapsed_statements"]) if i in text)
        q = Question(x["qid"], x["did"], x["cluster"], x["qtype"], x["text"], dt.datetime.fromisoformat(x["asked_at"]), x["gold"], (), True,
                     tuple(Evidence(i, r) for i, r in x["evidence"]) + tuple(Evidence(i, "future") for i in later), vals)
        if not _literal(q, d):
            continue
        first, again = "asks for the first value" in x["flags"], "old value holds again" in x["flags"]
        k = "past" if (first or again) and later else "now" if "superseded" in roles and vals else "other" if roles == {"current"} and not later else None
        if k is None:
            continue
        D[x["did"]] = d
        kind[q.qid] = k
        Q.append(q)
        p = past_version(q, d) if k == "now" else None
        if p is not None:
            Q.append(p)
            kind[p.qid] = "past"
            made.add(p.qid)
    return TestSet("ValidMem", D, Q, kind, made, unit="case")
