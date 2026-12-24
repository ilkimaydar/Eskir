"""Scoring without a paid judge: value-aware matching, an open judge with the published LongMemEval prompts, and
error classes computed from the evidence labels.

`canon` maps a text to comparable tokens: numbers in words or digits, money, times of day, durations and dates get
one spelling, stop words and plural endings go. `contains(response, value)` is true if the tokens of the value occur
in the response as one run. Matching is strict on purpose; the judge decides what matching cannot."""
from __future__ import annotations

import csv
import json
import math
import random
import re
from typing import Any, Iterable, Sequence

from .answer import Context
from .schema import Question
from .text import STOP, stem

_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_ORD = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
                                       "twelfth".split())}
_MON = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november "
                                       "december".split())}
_MON.update({m[:3]: i for m, i in list(_MON.items())} | {"sept": 9})
_MN = "|".join(sorted(_MON, key=len, reverse=True))
_NUMW = "|".join(sorted(list(_ONES) + list(_TENS), key=len, reverse=True))
_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\b\.?|p\.?m\b\.?)")
_MINSEC = re.compile(r"\b(\d{1,3}) ?(?:minutes?|mins?|m)(?:,? and|,)? (\d{1,2}) ?(?:seconds?|secs?|s)\b")
_COLON = re.compile(r"\b(\d{1,3}):(\d{2})\b")


def _number_words(s: str) -> str:
    """twenty-five -> 25, three hundred and ten -> 310, two thousand -> 2000; one, two, ... twenty -> digits."""
    toks = re.split(r"(\W+)", s)
    out: list[str] = []
    i = 0
    while i < len(toks):
        w = toks[i]
        if w in _ONES or w in _TENS:
            total, cur, j, last = 0, 0, i, i
            while j < len(toks):
                t = toks[j]
                if t in _ONES:
                    if j > i and cur % 10 and last != i:
                        break
                    if j > i and not (cur % 100 == 0 or (cur % 10 == 0 and _ONES[t] < 10)):
                        break
                    cur += _ONES[t]
                elif t in _TENS:
                    if j > i and cur % 100:
                        break
                    cur += _TENS[t]
                elif t == "hundred":
                    cur *= 100
                elif t == "thousand":
                    total, cur = total + cur * 1000, 0
                elif t == "million":
                    total, cur = total + cur * 1_000_000, 0
                elif t == "and" and cur and cur % 100 == 0 and j + 2 < len(toks) and \
                        (toks[j + 2] in _ONES or toks[j + 2] in _TENS):
                    j += 1
                    continue
                elif re.fullmatch(r"[ -]", t) and j + 1 < len(toks):
                    j += 1
                    continue
                else:
                    break
                last = j
                j += 1
            out.append(str(total + cur))
            i = last + 1
        else:
            out.append(w)
            i += 1
    return "".join(out)


def _date_tokens(s: str) -> str:
    def f(y: Any, m: Any, d: Any) -> str:
        y = str(int(y)) if y else ""
        return " date" + "_".join(x for x in (y or "y", f"{int(m):02d}" if m else "", f"{int(d):02d}" if d else "") if x) + " "
    s = re.sub(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", lambda m: f(m[1], m[2], m[3]) if int(m[2]) <= 12 else m[0], s)
    s = re.sub(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({_MN})\b\.?,?(?: (\d{{4}}))?\b",
               lambda m: f(m[3], _MON[m[2]], m[1]) if int(m[1]) <= 31 else m[0], s)
    s = re.sub(rf"\b({_MN})\b\.? (\d{{1,2}})(?:st|nd|rd|th)?\b(?!:)(?:,? (\d{{4}})\b)?",
               lambda m: f(m[3], _MON[m[1]], m[2]) if int(m[2]) <= 31 else m[0], s)
    s = re.sub(rf"\b({_MN})\b\.?,?(?: of)? (\d{{4}})\b", lambda m: f(m[2], _MON[m[1]], None), s)
    return s


def canon(text: Any) -> list[str]:
    s = str(text).lower()
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", " - "),
                 ("\u00a0", " ")):
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\bonce\b", "1 time", s)
    s = re.sub(r"\btwice\b", "2 times", s)
    s = re.sub(r"(\btimes?|\bhours?|\bminutes?|\bdays?|\bnights?|\d) (?:an?|per|each|every) (hour|day|night|week|month|year)\b",
               r"\1 per\2", s)
    s = re.sub(r"\ban? (hour|minute|day|week|month|year)\b", r"1 \1", s)
    s = _number_words(s)
    s = re.sub(r"\b(\d+(?:\.\d+)?) ?k\b(?! ?(?:run|race|m\b|km))", lambda m: str(int(float(m[1]) * 1000)), s)
    s = re.sub(r"\b(\d+(?:\.\d+)?) ?million\b", lambda m: str(int(float(m[1]) * 1_000_000)), s)
    s = re.sub(r"[$\u20ac\u00a3] ?(?=\d)", " ", s)                                    # the currency is not compared
    s = re.sub(r"\b(\d+(?:\.\d+)?) ?(?:dollars?|usd|bucks|euros?)\b", r"\1", s)
    s = _MINSEC.sub(lambda m: f" dur{int(m[1])}_{int(m[2]):02d} ", s)
    s = _CLOCK.sub(lambda m: f" clock{int(m[1])}_{m[2] or '00'}{m[3][0]} ", s)
    s = _date_tokens(s)
    s = _COLON.sub(lambda m: f" dur{int(m[1])}_{m[2]} ", s)
    s = re.sub(r"\b(" + "|".join(_ORD) + r")\b", lambda m: f"{_ORD[m[1]]}th", s)
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1th", s)
    s = re.sub(r"(?<=\d)(?=(?:hours?|minutes?|days?|weeks?|months?|years?|miles?|lbs?)\b)", " ", s)
    toks = re.findall(r"[a-z0-9_]+(?:\.\d+)?(?:'[a-z]+)?", s)
    return [stem(t) for t in toks if t not in STOP or t in ("no", "not")]


def _run_in(a: Sequence[str], b: Sequence[str]) -> bool:
    """b occurs in a as one run; clock times without am/pm and dates without a year match their fuller forms."""
    def eq(x: str, y: str) -> bool:
        if x == y:
            return True
        if y.startswith("clock") and x.startswith("dur"):
            return y[5:-1] == x[3:]
        if y.startswith("dur") and x.startswith("clock"):
            return x[5:-1] == y[3:]
        if y.startswith("date") and x.startswith("date"):
            p, q = x[4:].split("_"), y[4:].split("_")
            return len(p) == len(q) and all(u == v or "y" in (u, v) for u, v in zip(p, q))
        return False
    n = len(b)
    return n > 0 and any(all(eq(a[i + j], b[j]) for j in range(n)) for i in range(len(a) - n + 1))


def polarity(text: str) -> str | None:
    m = re.match(r"\W*(yes|yeah|yep|no|nope|not)\b", text.lower())
    return None if not m else "yes" if m[1].startswith("ye") else "no"


def alternatives(gold: str) -> list[str]:
    """'25 minutes and 50 seconds (or 25:50)' -> both readings; a trailing explanation in brackets is dropped."""
    out = [gold]
    m = re.match(r"^(.*?)\s*\((?:or )?(.*?)\)\.?\s*(.*)$", gold, re.S)
    if m:
        out.append((m[1] + " " + m[3]).strip())
        if re.match(r"^.*?\(or ", gold):
            out.append(m[2])
    return [x for x in out if x]


def contains(response: str, value: str) -> bool:
    v = canon(value)
    if v in (["yes"], ["no"]):
        return polarity(response) == v[0]
    return _run_in(canon(response), v)


def match(response: str, q: Question) -> bool:
    return any(contains(response, g) for g in [*alternatives(q.gold), *q.gold_aliases])


def names_other(response: str, q: Question) -> bool:
    """The answer names the other value of a changed pair: the outdated one, or for a question about the past the later one. An
    answer that names both counts as right by `match`; tables show how many there are."""
    r = response.rsplit("</think>", 1)[-1]
    return any(contains(r, v) for v in (q.outdated_values or q.future_values))


def exact(response: str, q: Question) -> bool:
    r = canon(response)
    return any(r == canon(g) for g in [*alternatives(q.gold), *q.gold_aliases])


def token_f1(response: str, gold: str) -> float:
    a, b = canon(response), canon(gold)
    if not a or not b:
        return float(a == b)
    left, hit = list(b), 0
    for t in a:
        if t in left:
            left.remove(t)
            hit += 1
    return 0.0 if hit == 0 else 2 * hit / (len(a) + len(b))


_ABST = re.compile(r"\bi (?:do not|don't|dont) know\b|\bnot (?:mentioned|specified|stated|provided|available|clear|given|"
                   r"recorded|enough information)\b|\bno (?:information|mention|record|memory|memories|details?)\b|"
                   r"\b(?:cannot|can't|can not|unable to) (?:be )?(?:determined?|tell|answer|find|say)\b|"
                   r"\binsufficient\b|\b(?:do not|don't|does not|doesn't) (?:contain|mention|say|include|specify|have)\b|"
                   r"\bunknown\b", re.I)


def abstains(response: str) -> bool:
    return bool(_ABST.search(response.replace("\u2019", "'"))) or not response.strip()


# ------------------------------------------------------------------------------------------------------- the judge
def judge_messages(q: Question, response: str, prompts: dict[str, str]) -> list[dict[str, str]]:
    p = json.loads(prompts["judge_longmemeval"])
    task = "abstention" if not q.answerable else q.judge_task if q.judge_task in p else "general"
    a, b, c, d = p[task].split("{}")
    return [{"role": "user", "content": a + q.text + b + q.gold + c + response + d}]


def read_verdict(out: str, reasoning: bool = False) -> bool | None:
    """The published rule: correct if the output contains 'yes'. Of a reasoning model only the final part counts; if
    it was cut off before that part the answer is None and the strict match decides."""
    s = out.lower()
    for cut in ("assistantfinal", "</think>", "<|channel|>final<|message|>"):
        if cut in s:
            return "yes" in s.rsplit(cut, 1)[1]
    return None if reasoning else "yes" in s


# --------------------------------------------------------------------------------------------------- error classes
CLASSES = ("correct", "outdated fact", "future fact", "wrong person", "should have abstained", "not retrieved",
           "model error")


def evidence_values(q: Question, text_of: dict[str, str]) -> dict[str, tuple[set[str], tuple[str, ...]]]:
    """Per role the labelled turns and those values of the role that occur in them word for word. A turn often states
    several facts, so a memory made from it counts as evidence only if it also holds such a value; roles without a
    literal value (yes/no answers, derived values, questions without version labels) count by turn alone."""
    vals = {"current": q.gold_aliases, "superseded": q.outdated_values, "future": q.future_values,
            "other": q.other_values}
    out = {}
    for r, vs in vals.items():
        ids = set(q.ids(r))
        out[r] = (ids, tuple(v for v in vs if canon(v) not in (["yes"], ["no"])
                             and any(contains(text_of.get(t, ""), v) for t in ids)))
    return out


def context_flags(q: Question, ctx: Context, ev: dict[str, tuple[set[str], tuple[str, ...]]] | None = None) -> dict[str, bool]:
    """What the context held, from labels and dates alone (no model)."""
    ev = ev or {r: (set(q.ids(r)), ()) for r in ("current", "superseded", "future", "other")}
    got: dict[str, set[str]] = {}
    for r, (ids, vs) in ev.items():
        got[r] = {t for m in ctx.used for t in ids & set(m.tids) if not vs or any(contains(m.text, v) for v in vs)}
    cur = ev["current"][0]
    need = cur if not ev["current"][1] else set(list(cur)[:1])       # one statement of the value is enough
    return {"has_current": bool(got["current"]), "all_current": bool(cur) and len(got["current"]) >= len(need),
            "has_superseded": bool(got["superseded"]),
            "superseded_only": bool(got["superseded"]) and not got["current"],
            "one_holds_both": any(all(ids & set(m.tids) and (not vs or any(contains(m.text, v) for v in vs))
                                      for ids, vs in (ev["current"], ev["superseded"])) for m in ctx.used),
            "has_future": bool(got["future"]),                       # the labelled later statement on the same matter
            "any_later": any(m.said_at > q.at for m in ctx.used),       # any statement made after the time asked about
            "has_other": bool(got["other"]), "labelled": bool(cur), "labelled_old": bool(ev["superseded"][0])}


def first_ranks(ranked: Sequence[Any], ev: dict[str, tuple[set[str], tuple[str, ...]]]) -> dict[str, int]:
    """Place of the best-ranked memory that holds the valid, the outdated, a later, another person's statement
    (1 = top, 0 = not among the ranked ones)."""
    out = {}
    for r, (ids, vs) in ev.items():
        out[r] = next((i for i, m in enumerate(ranked, 1) if ids & set(m.tids) and
                       (not vs or any(contains(m.text, v) for v in vs))), 0) if ids else 0
    return out


def says(response: str, values: Iterable[str]) -> bool:
    return any(contains(response, v) for v in values)


def classify(q: Question, response: str, correct: bool, ctx: Context,
             ev: dict[str, tuple[set[str], tuple[str, ...]]] | None = None) -> tuple[str, dict[str, bool]]:
    """One class per answer. Order: a wrong answer that states a value which the labels list as outdated, later or
    someone else's gets that class; otherwise the context decides between retrieval and the reading model."""
    f = context_flags(q, ctx, ev)
    f.update(says_outdated=says(response, q.outdated_values), says_future=says(response, q.future_values),
             says_other=says(response, q.other_values), abstained=abstains(response))
    if correct:
        return "correct", f
    if f["says_outdated"]:
        return "outdated fact", f
    if f["says_future"]:
        return "future fact", f
    if f["says_other"]:
        return "wrong person", f
    if not q.answerable:
        return "should have abstained", f
    if f["labelled"] and not f["all_current"]:
        return "not retrieved", f
    return "model error", f


# ---------------------------------------------------------------------------------------------- audit of the judge
def stress_items(questions: Sequence[Question], seed: int = 20261223, n: int = 100) -> list[dict[str, Any]]:
    """Answers whose truth is known by construction: outdated value, gold of another question, the gold itself."""
    rnd = random.Random(seed)
    qs = [q for q in questions if q.answerable]
    out: list[dict[str, Any]] = []
    old = [q for q in qs if q.outdated_values and not match(q.outdated_values[0], q)]
    for q in rnd.sample(old, min(n, len(old))):
        out.append({"q": q, "response": q.outdated_values[0], "truth": False, "kind": "outdated value"})
    for q in rnd.sample(qs, min(n, len(qs))):
        same = [x for x in qs if x.qtype == q.qtype and x.qid != q.qid and not match(x.gold, q) and not match(q.gold, x)]
        if same:
            out.append({"q": q, "response": rnd.choice(same).gold, "truth": False, "kind": "answer of another question"})
    for q in rnd.sample(qs, min(n, len(qs))):
        out.append({"q": q, "response": q.gold, "truth": True, "kind": "the gold answer"})
    return out


def audit_sample(rows: Sequence[dict[str, Any]], path: str, key_path: str, n: int = 100, seed: int = 20261223) -> int:
    """`n` answers for a second reader. Half of them, if there are enough, are cases where the judge and the strict
    match disagree. The verdicts go to a separate key file, so that the reader does not see them."""
    rnd = random.Random(seed)
    uniq: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        uniq.setdefault((r["qid"], r["response"]), r)
    a = [r for r in uniq.values() if bool(r["judge"]) != bool(r["match"])]
    b = [r for r in uniq.values() if bool(r["judge"]) == bool(r["match"])]
    rnd.shuffle(a), rnd.shuffle(b)
    take = a[:n // 2]
    take += b[:n - len(take)]
    take += a[n // 2:n // 2 + n - len(take)]
    rnd.shuffle(take)
    with open(path, "w", newline="", encoding="utf-8") as f, open(key_path, "w", newline="", encoding="utf-8") as g:
        w, z = csv.writer(f), csv.writer(g)
        w.writerow(["item", "question", "asked_at", "gold", "response", "reader_label (yes/no)", "reader_comment"])
        z.writerow(["item", "qid", "method", "model", "judge", "match"])
        for i, r in enumerate(take, 1):
            w.writerow([i, r["question"], r["asked_at"], r["gold"], r["response"], "", ""])
            z.writerow([i, r["qid"], r["method"], r["model"], int(r["judge"]), int(r["match"])])
    return len(take)


def agreement(path: str, key_path: str) -> dict[str, Any]:
    """Judge against the second reader: agreement, Cohen's kappa, false accepts and false rejects with counts."""
    lab = {r["item"]: r["reader_label (yes/no)"].strip().lower() for r in csv.DictReader(open(path, encoding="utf-8"))}
    key = {r["item"]: r for r in csv.DictReader(open(key_path, encoding="utf-8"))}
    ab = [(lab[i] == "yes", key[i]["judge"] == "1") for i in key if lab.get(i) in ("yes", "no")]
    n = len(ab)
    if n == 0:
        return {"n": 0}
    po = sum(x == y for x, y in ab) / n
    pa, pb = sum(x for x, _ in ab) / n, sum(y for _, y in ab) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    no, yes = [y for x, y in ab if not x], [y for x, y in ab if x]
    return {"n": n, "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else math.nan,
            "false_accepts": [sum(no), len(no)], "false_rejects": [sum(not y for y in yes), len(yes)]}
