"""Items for measuring a reader: a question, the needed statement, the outdated one(s) and unrelated ones, from
public sets, and the prompts and scoring that go with them. No text is written by us except the prompt frame."""
from __future__ import annotations

import datetime as dt
import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from memeval.scoring import contains
from memeval.text import words

from .rules import _NUM, sentences

SEED = "20261223"


@dataclass(frozen=True)
class Line:
    text: str
    stamp: str                                           # "2023-05-25 Thu" or "statement 312"
    place: float                                         # order of time


@dataclass(frozen=True)
class Item:
    iid: str
    source: str
    question: str
    asked: str                                           # date of the question, empty if the source has none
    needed: Line
    outdated: tuple[Line, ...]
    others: tuple[Line, ...]
    right: tuple[str, ...]
    old: tuple[str, ...]
    choices: tuple[tuple[str, str], ...] = ()            # letter and text; right and old are then letters


def order_by_hash(xs: Sequence[Any], key: Any, salt: str) -> list[Any]:
    return sorted(xs, key=lambda x: hashlib.sha256((SEED + salt + str(key(x))).encode()).hexdigest())


def _day(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%d %a")


def from_longmemeval(cases: Sequence[Any], n_others: int = 5) -> list[Item]:
    """From study.Case objects of the questions about a present value that was replaced."""
    out = []
    for c in cases:
        q = c.q
        new = [m for _, _, m in c.labelled["current"]]
        old = [m for _, _, m in c.labelled["superseded"]]
        if not new or not old or not q.outdated_values:
            continue
        right = tuple(q.gold_aliases) or (q.gold,)
        marked = {m.mid for m in new + old}
        turns = {t for m in new + old for t in m.tids}
        rest = [u for u in c.units if u.mid not in marked and not turns & set(u.tids)
                and not any(contains(u.text, v) and set(words(u.text)) & set(words(q.text)) for v in (*right, *q.outdated_values))][:n_others]
        line = lambda m: Line(f"{m.speaker}: {' '.join(m.text.split())}", _day(m.said_at), m.said_at.timestamp())  # noqa: E731
        out.append(Item(q.qid, "LongMemEval", q.text, _day(q.asked_at), line(new[-1]), (line(old[-1]),), tuple(map(line, rest)), right, tuple(q.outdated_values)))
    return out


def about_the_past(items: Sequence[Item]) -> list[Item]:
    """The same pairs asked for the earlier value: "As of <a day between the two statements>, ...". The older statement is
    now the needed one and the newer one misleads. Context "outdated" then holds the newer statement alone: what a memory
    shows that has closed the older one."""
    out = []
    for it in items:
        old, new = it.outdated[-1], it.needed
        a, b = dt.datetime.fromtimestamp(old.place, dt.timezone.utc).date(), dt.datetime.fromtimestamp(new.place, dt.timezone.utc).date()
        if (b - a).days < 2 or it.choices or not it.old:
            continue
        day = a + (b - a) / 2
        q = f"As of {day.day} {day:%B %Y}: {it.question}"
        out.append(Item(it.iid + "@past", it.source + ", past", q, it.asked, old, (new,), it.others, it.old, it.right))
    return out


def from_validmem(bundle: Mapping[str, Any], n_others: int = 5) -> list[Item]:
    D = {d["did"]: d for d in bundle["dialogues"]}
    pool = [(s["turns"][0]["text"], s["when"]) for d in bundle["dialogues"] for s in d["sessions"] if s["turns"][0]["text"].isascii()]
    out = []
    for q in bundle["questions"]:
        ev = {i: r for i, r in q["evidence"]}
        ss = {s["sid"]: s for s in D[q["did"]]["sessions"]}
        new, old = [ss[i] for i, r in ev.items() if r == "current"], [ss[i] for i, r in ev.items() if r == "superseded"]
        txt = " ".join([q["text"], q["gold"], *[s["turns"][0]["text"] for s in ss.values()]])
        if not new or not old or not q["answerable"] or q["flags"] or not txt.isascii() or not q["wrong_answers"]:
            continue
        line = lambda t, w: Line(f"user: {t}", _day(dt.datetime.fromisoformat(w)), dt.datetime.fromisoformat(w).timestamp())  # noqa: E731
        own = [line(s["turns"][0]["text"], s["when"]) for i, s in ss.items() if i not in ev]
        used = set(words(txt))
        for t, w in order_by_hash(pool, lambda x: q["qid"] + x[0] + x[1], "fill"):
            if len(own) >= n_others:
                break
            if w[:10] <= q["asked_at"][:10] and not used & set(words(t)):          # nothing that was said after the question
                own.append(line(t, w))
                used |= set(words(t))
        out.append(Item(q["qid"], "ValidMem", q["text"], _day(dt.datetime.fromisoformat(q["asked_at"])), line(new[-1]["turns"][0]["text"], new[-1]["when"]),
                        tuple(line(s["turns"][0]["text"], s["when"]) for s in old[-2:]), tuple(own[:n_others]), (q["gold"],), tuple(q["wrong_answers"])))
    return out


def from_membench(bundle: Mapping[str, Any], n: int = 120, n_others: int = 5) -> list[Item]:
    D = {d["did"]: d for d in bundle["dialogues"]}
    out = []
    qs = [q for q in bundle["questions"] if q.get("outdated_choice") and {r for _, r in q["evidence"]} >= {"current", "superseded"}]
    for q in order_by_hash(qs, lambda x: x["qid"], "membench")[:n]:
        at = {t["tid"]: (t["text"], s["when"], i * 1000 + j) for i, s in enumerate(D[q["did"]]["sessions"]) for j, t in enumerate(s["turns"])
              if t["speaker"] == "user" and s["when"] <= q["asked_at"]}                    # nothing that was said after the question
        line = lambda t: Line(f"user: {' '.join(at[t][0].split())}", _day(dt.datetime.fromisoformat(at[t][1])), at[t][2])  # noqa: E731
        ev = [(i, r) for i, r in q["evidence"] if i in at]
        new, old = [i for i, r in ev if r == "current"], [i for i, r in ev if r == "superseded"]
        if not new or not old:
            continue
        bad = {*new, *old}
        vals = [v for k, v in q["choices"].items()]
        rest = [t for t in order_by_hash(list(at), lambda t: q["qid"] + t, "other") if t not in bad and not any(contains(at[t][0], v) for v in vals)][:n_others]
        out.append(Item(q["qid"], "MemBench", q["text"], _day(dt.datetime.fromisoformat(q["asked_at"])), line(new[-1]), (line(old[-1]),), tuple(map(line, rest)),
                        (q["gold"],), (q["outdated_choice"],), tuple(sorted((k, str(v)) for k, v in q["choices"].items()))))
    return out


def from_fact_list(context: str, questions: Sequence[str], answers: Sequence[Sequence[str]], groups: Mapping[str, Sequence[tuple[int, str]]],
                   n_others: int = 5, tag: str = "mab") -> list[Item]:
    """MemoryAgentBench: a numbered list of facts in which a later fact replaces an earlier one. `groups`: beginning of a
    sentence -> its (number, value) pairs, as data/loaders.py finds them."""
    F = {int(a): t.strip() for a, t in re.findall(r"^\s*(\d+)\.\s+(.+)$", context, flags=re.M)}
    line = lambda i: Line(F[i], f"statement {i}", i)  # noqa: E731
    low = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))  # noqa: E731
    out = []
    for n, (q, a) in enumerate(zip(questions, answers)):
        gold = {low(x) for x in a}
        hits = [(len(set(words(k)) & set(words(q))), k) for k, v in groups.items() if low(v[-1][1]) in gold]
        hits = [h for h in hits if h[0] > 0]
        if not hits:
            continue
        v = groups[max(hits)[1]]
        nums = {i for i, _ in v}
        w = set(words(q)) | set(words(max(hits)[1]))
        rest = [i for i in order_by_hash(list(F), lambda i: f"{q}{i}", "fact") if i not in nums and not w & set(words(F[i]))][:n_others]
        old = [x for i, x in v[:-1] if low(x) not in gold]
        if old:
            out.append(Item(f"{tag}-{n}", "MemoryAgentBench", q, "", line(v[-1][0]), (line([i for i, x in v[:-1] if low(x) not in gold][-1]),), tuple(map(line, rest)), tuple(a), tuple(old)))
    return out


CONTEXTS = ("needed", "both", "outdated", "neither")


def lines_of(it: Item, context: str) -> list[Line]:
    """Equal number of statements in "needed" and "both": the outdated ones take the place of unrelated ones."""
    h = len(it.outdated)
    k = max(0, len(it.others) - h)
    return {"needed": [it.needed, *it.others], "both": [it.needed, *it.outdated, *it.others[:k]],
            "outdated": [*it.outdated, *it.others[:k]], "neither": list(it.others)}[context]


HEAD = {"A": "You help a person by remembering their past conversations. Answer the question with the memories below.\n"
             "Each line is one memory and starts with the {mark}. The lines are in order of time; a later statement can replace an earlier one.\n"
             "Use only these memories. If they do not contain the answer, reply exactly: I don't know.",
        "N": "You help a person by remembering their past conversations. Answer the question with the memories below.\n"
             "Each line is one memory and starts with the {mark}. The lines are in order of time, the newest first; a later statement can replace an earlier one.\n"
             "Use only these memories. If they do not contain the answer, reply exactly: I don't know.",
        "B": "You help a person by remembering their past conversations. Answer the question with the memories below.\n"
             "Each line is one memory and starts with the {mark}.\n"
             "Use only these memories. If they do not contain the answer, reply exactly: I don't know."}


def prompt(it: Item, context: str, form: str) -> list[dict[str, str]]:
    """Form A: oldest note first; N: newest first; B: in random order, without a word about order or replacement."""
    ls = lines_of(it, context)
    if form in ("A", "N"):
        ls = sorted(ls, key=lambda x: x.place, reverse=form == "N")
    else:
        random.Random(SEED + it.iid).shuffle(ls)
    mark = "date on which it was said" if it.needed.stamp[:4].isdigit() else "number of the statement; higher numbers were said later"
    u = HEAD[form].format(mark=mark) + "\n\nMemories:\n" + "\n".join(f"[{x.stamp}] {x.text}" for x in ls) + "\n\n"
    if it.asked:
        u += f"Current date: {it.asked}\n"
    u += f"Question: {it.question}\n"
    if it.choices:
        u += "\n".join(f"{k}. {v}" for k, v in it.choices) + "\nReply with the letter of the right option only."
    else:
        u += "Reply with the answer only, in one short sentence."
    return [{"role": "user", "content": u}]


def grade(it: Item, response: str) -> str:
    """right, outdated (states the old value and not the right one), other."""
    r = response.rsplit("</think>", 1)[-1].strip()
    if it.source == "BEAM":                              # every number and month of the right answer has to be there
        v = value_words(r)
        return "right" if set(it.right) <= v else "outdated" if v & set(it.old) else "other"
    if it.choices:
        m = re.search(r"\b([A-D])\b", r)
        x = m[1] if m else ""
        return "right" if x in it.right else "outdated" if x in it.old else "other"
    if any(contains(r, v) for v in it.right):
        return "right"
    return "outdated" if any(contains(r, v) for v in it.old) else "other"


_MONTH = {m: str(i) for i, m in enumerate("january february march april may june july august september october november december".split(), 1)}


def value_words(text: str) -> frozenset[str]:
    """Numbers (digits or words) and names of months: what the answer to an update question of BEAM consists of."""
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    num = {m.lstrip("0") or "0" for m in re.findall(r"\d+(?:\.\d+)?", t)}
    return frozenset(num | {_NUM[w] for w in re.findall(r"[a-z]+", t) if w in _NUM} | {w for w in re.findall(r"[a-z]+", t) if w in _MONTH and (w != "may" or re.search(r"\bmay \d|\d(?:st|nd|rd|th)? (?:of )?may\b", t))})


def _window(text: str, score: Any, limit: int = 90) -> str:
    """The sentence with the highest score and its neighbours, at most `limit` words; code blocks are left out."""
    s = [x for x in sentences(re.sub(r"```.*?(?:```|$)", " ", text, flags=re.S), 60)]
    if not s:
        return ""
    b = max(range(len(s)), key=lambda i: (score(s[i]), -i))
    lo = hi = b
    while True:
        more = [i for i in (lo - 1, hi + 1) if 0 <= i < len(s) and len(" ".join(s[min(lo, i):max(hi, i) + 1]).split()) <= limit and max(hi, i) - min(lo, i) <= 2]
        if not more:
            return " ".join(" ".join(s[lo:hi + 1]).split())
        lo, hi = min(lo, more[0]), max(hi, more[0])


def from_beam(bundle: Mapping[str, Any], n_others: int = 5) -> list[Item]:
    """Update questions whose answer holds a number or a date. Messages are long, so an item shows the passage with the value.
    Old and new message mostly stand on one day: the stamp carries the minute, which follows the order of the source."""
    D = {d["did"]: d for d in bundle["dialogues"]}
    out = []
    for q in bundle["questions"]:
        if q["qtype"] != "knowledge_update" or q["flags"]:
            continue
        gold = value_words(q["gold"]) - value_words(q["text"])
        role = {i: r for i, r in q["evidence"]}
        msgs = {t["tid"]: (t["text"], dt.datetime.fromisoformat(s["when"])) for s in D[q["did"]]["sessions"] for t in s["turns"] if t["speaker"] == "user"}
        new, old = [i for i, r in role.items() if r == "current" and i in msgs], [i for i, r in role.items() if r == "superseded" and i in msgs]
        if not gold or not new or not old or set(new) & set(old):
            continue
        ask = set(words(q["text"]))
        near = lambda s: len(ask & set(words(s)))  # noqa: E731
        line = lambda i, f: Line(f"user: {_window(msgs[i][0], f)}", msgs[i][1].strftime("%Y-%m-%d %a %H:%M"), msgs[i][1].timestamp())  # noqa: E731
        a = [x for x in (line(i, lambda s: (len(gold & value_words(s)), near(s))) for i in new) if gold <= value_words(x.text)]
        if not a:
            continue
        talk = ask | set(words(a[-1].text))                                       # the old passage speaks of the same thing: it has a value and shares words
        b = [x for x in (line(i, lambda s: (bool(value_words(s) - gold), 2 * near(s) + len(talk & set(words(s))))) for i in old)
             if not gold <= value_words(x.text) and value_words(x.text) - gold and near(x.text) >= 2]
        if not b or max(x.place for x in b) >= a[-1].place:
            continue
        free = [i for i in order_by_hash(list(msgs), lambda i: q["qid"] + i, "beam") if i not in role]
        rest = [x for x in (line(i, lambda s: -near(s)) for i in free[:80]) if len(x.text.split()) >= 8 and len(ask & set(words(x.text))) <= 1 and not gold <= value_words(x.text)][:n_others]
        right = tuple(sorted(gold))
        out.append(Item(q["qid"], "BEAM", q["text"], "", a[-1], (b[-1],), tuple(rest), right, tuple(sorted(value_words(b[-1].text) - gold - value_words(q["text"]) - value_words(a[-1].text)))))
    return out
