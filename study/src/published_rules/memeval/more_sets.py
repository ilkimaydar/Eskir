"""More public sets in the form of the harness, read through the dataset agent's loaders (module `L` = data/loaders.py, unchanged).
Each function yields (dialogues, questions, notes) in parts that fit into memory.

Level of the evidence labels, as the sources give them:
  statement  LongMemEval-M, BEAM, MemBench (turn or message named by the source), MMEnterprise-Bench (record)
  located    STALE, HaluMem: the source names the session and gives the statement in its own words; the user turn of that
             session that shares most content words with it is taken (by_statement), else the question gets no version labels
  session    RUMBA, and the same two sets once more: "shown" means that some user turn of the session is shown, so these
             numbers are upper values"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from typing import Any, Iterator, Sequence

from .datasets import from_bundle, longmemeval, look_back, pick
from .schema import Dialogue, Evidence, Question, Session
from .text import words

Part = tuple[dict[str, Dialogue], list[Question], dict[str, int]]
LEAST = 1 / 3                        # share of the statement's content words that the turn has to contain
BEAM_FILES = {"100K": ["beam_100k"], "500K": ["beam_500k"], "1M": ["beam_1m"], "10M": ["beam_10m_0", "beam_10m_1"]}


def by_statement(session: Session, statement: str) -> str | None:
    """The user turn that states a published statement: largest share of its content words, the earlier one if equal."""
    want = set(words(statement))
    best, tid = 0.0, None
    for t in session.turns:
        if t.speaker == "user" and want:
            x = len(want & set(words(t.text))) / len(want)
            if x > best:
                best, tid = x, t.tid
    return tid if best >= LEAST else None


def longmemeval_m(L: Any) -> Iterator[Part]:
    """The 78 questions about a changed value in histories of about 480 sessions. The file is read as a stream; its
    checksum is known at the end, so nothing is given out before."""
    raw = [x for x in L.stream_records("longmemeval_m") if x["question_type"] == "knowledge-update"]
    for x in raw:
        D, Q = longmemeval([x])
        yield D, Q, dict(Counter(f for q in Q for f in q.flags))


def longmemeval_back(raw: list[dict[str, Any]]) -> Iterator[Part]:
    """"As of <a day between the two statements>: ...", asked at the end of the history: the older value is right."""
    for x in raw:
        D, Q = longmemeval([x], pit=True)
        Q = [q for q in look_back(D, Q) if q.answerable]
        if Q:
            yield D, Q, {}


def beam(L: Any, tier: str) -> Iterator[Part]:
    """Dates from the source, minutes inside a day from its order (one date covers a batch of messages)."""
    for name in BEAM_FILES[tier]:
        rows = L.read_parquet(L.fetch(name), ["conversation_id", "chat", "probing_questions"])
        while rows:
            D, Q = from_bundle(L.parse_beam([rows.pop(0)], tier))
            yield D, Q, dict(Counter("flagged" for q in Q if q.flags))


def membench(L: Any) -> Iterator[Part]:
    """Corrections inside one session: the old value was never true."""
    D, Q = from_bundle(L.parse_membench(json.loads(L.fetch("membench_ku")), gold="value"))
    for a in range(0, len(Q), 200):
        part = Q[a:a + 200]
        yield {q.did: D[q.did] for q in part}, part, {}


def mmenterprise(L: Any) -> Iterator[Part]:
    """Workspace records, one store per project, filled up to the time of the question. Questions whose evidence is an image
    (a record without text) are left out."""
    D, Q = from_bundle(L.parse_mmenterprise(json.loads(L.fetch("mmenterprise_questions")), json.loads(L.fetch("mmenterprise_corpus"))))
    for d in D:
        text = {t.tid: bool(t.text.strip()) for s in D[d].sessions for t in s.turns}
        mine = [q for q in Q if q.did == d and q.ids("current")]
        part = [q for q in mine if all(text[t] for t in q.ids("current"))]
        if part:
            yield {d: D[d]}, part, {"evidence without text, left out": len(mine) - len(part)}


def _located(D: dict[str, Dialogue], q: Question, stated: list[tuple[str, str, str]]) -> tuple[Question, str]:
    """`stated`: (session id, statement, role). All statements of the role current and at least one superseded one have
    to be found; a turn that is found for both roles counts for neither."""
    at = {s.sid: s for s in D[q.did].sessions}
    ev = [(by_statement(at[s], t) if s in at else None, r) for s, t, r in stated]
    cur, old = {t for t, r in ev if r == "current"}, {t for t, r in ev if r == "superseded" and t}
    if None in cur or not cur:
        return replace(q, evidence=(), flags=(*q.flags, "statement not located")), "valid statement not located"
    if cur & old:
        return replace(q, evidence=tuple(Evidence(t) for t in sorted(cur)), flags=(*q.flags, "one turn, two values")), "one turn states both"
    had = any(r == "superseded" for _, _, r in stated)
    return replace(q, evidence=tuple([Evidence(t) for t in sorted(cur)] + [Evidence(t, "superseded") for t in sorted(old)])), \
        "located" if old else "outdated statement not located" if had else "no outdated statement"


def stale(L: Any, located: bool = True) -> Iterator[Part]:
    """The new statement implies the change without saying it. Three queries of each history share the statements."""
    raw = json.loads(L.fetch("stale"))
    while raw:
        rows = [raw.pop(0) for _ in range(min(50, len(raw)))]
        D, Q = from_bundle(L.parse_stale(rows))
        by = {x["uid"]: x for x in rows}
        out, n = [], Counter()
        for q in Q if located else ():
            x = by[q.did]
            a, b = x["relevant_session_index"]
            q2, how = _located(D, q, [(f"{a:03d}", x["M_old"], "superseded"), (f"{b:03d}", x["M_new"], "current")])
            out.append(replace(q2, outdated_values=()))              # the source gives sentences, not values
            n[how] += 1
        yield D, out if located else [replace(q, outdated_values=()) for q in Q], dict(n)


def halumem(L: Any, located: bool = True, others: int = 600) -> Iterator[Part]:
    """All questions whose evidence replaced an older version, and `others` more in a fixed random order."""
    B = L.parse_halumem(L.fetch("halumem_medium").decode("utf-8").splitlines())
    D, Q = from_bundle(B)
    F = {f["fid"]: f for f in B["facts"]}
    named = {q["qid"]: q["evidence_facts"] for q in B["questions"]}
    out, n = [], Counter()
    for q in Q:
        st, todo = [], []
        for i, _ in named[q.qid]:
            st.append((f"{F[i]['session']:03d}", F[i]["value"], "current"))
            todo += F[i]["old"]
        while todo:
            o = F[todo.pop()]
            st.append((f"{o['session']:03d}", o["value"], "superseded"))
            todo += o["old"]
        if not st or not q.answerable:
            continue
        q2, how = _located(D, q, st) if located else (q, "by session")
        out.append(replace(q2, outdated_values=(), future_values=()))
        n[how] += 1
    keep = [q for q in out if q.ids("superseded")]
    keep += pick([q for q in out if q.ids("current") and not q.ids("superseded")], others)
    for i, d in enumerate(D):
        part = [q for q in keep if q.did == d]
        if part:
            yield {d: D[d]}, part, dict(n) if i == 0 else {}


RUMBA_JUDGE = {"UpdatingInfo": "knowledge-update", "DateExtraction": "temporal-reasoning", "CalendarUnderstanding": "temporal-reasoning",
               "TemporalCommonsense": "temporal-reasoning", "TemporallyModifiedGeneralReasoning": "temporal-reasoning"}


def by_answer(session: Session, question: str, gold: str) -> str | None:
    """The user turn of a labelled session that gives the answer: largest share of the content words of the gold answer, then
    most words in common with the question. None if no turn holds a third of the answer's words."""
    g, w = set(words(gold)), set(words(question))
    best = max(((len(g & x) / len(g) if g else 0.0, len(w & x), -i, t.tid) for i, t in enumerate(session.turns) if t.speaker == "user" for x in [set(words(t.text))]), default=(0.0, 0, 0, None))
    return best[3] if best[0] >= LEAST else None


def rumba_located(D: dict[str, Dialogue], Q: Sequence[Question]) -> tuple[list[Question], Counter]:
    """Labels by turn in place of labels by session, by rule: in a session with valid evidence the turn that gives the answer
    (by_answer), in a session with an outdated one the user turn with most words of the question, at least a third. Sessions
    without such a turn drop out; a question whose valid evidence is not found has no evidence labels (its answer still counts)."""
    out, n = [], Counter()
    for q in Q:
        at = {t.tid: s for s in D[q.did].sessions for t in s.turns}
        new, old = ({at[t].sid: at[t] for t in q.ids(r)} for r in ("current", "superseded"))
        a = {k: by_answer(s, q.text, q.gold) for k, s in new.items()}
        b = {k: by_statement(s, q.text) for k, s in old.items()}
        ok = bool(a) and all(a.values())
        cur = {t for t in a.values() if t}
        sup = {t for t in b.values() if t} - cur
        n["valid evidence " + ("located" if ok else "not located" if a else "not named")] += 1
        n["outdated evidence " + ("located" if sup else "not located" if b else "not named")] += 1
        keep = ok or (not a and not q.answerable)
        ev = tuple([Evidence(t) for t in sorted(cur)] + [Evidence(t, "superseded") for t in sorted(sup)]) if keep else ()
        out.append(replace(q, evidence=ev, flags=q.flags if q.ids("superseded") == () or sup else (*q.flags, "outdated turn not located")))
    return out, n


def rumba_questions(L: Any) -> tuple[dict[str, Dialogue], list[Question]]:
    """All 85 dialogues and 1,543 questions. User turns written by people, English by machine translation; evidence is known by
    session. Flag "changed": a question for the newest value of a fact (in 106 of 201 cases both values stand in one session);
    flag "deleted": a question for a fact that the user asked to forget (for 49 of 88 only the request is named).
    The published judge prompts of LongMemEval are chosen by type of question."""
    D, Q = from_bundle(L.parse_rumba(L.stream_records("rumba_en")))
    return D, [replace(q, judge_task=RUMBA_JUDGE.get(q.qtype, "single-session-user"), flags=(*q.flags, *({"UpdatingInfo": ["changed"], "DeleteInfo": ["deleted"]}.get(q.qtype, [])))) for q in Q]


def rumba(L: Any) -> Iterator[Part]:
    D, Q = rumba_questions(L)
    Q = [q for q in Q if q.evidence]
    for d in D:
        part = [q for q in Q if q.did == d]
        if part:
            yield {d: D[d]}, part, {}
