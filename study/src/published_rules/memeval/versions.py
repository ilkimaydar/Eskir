"""Real edits: texts that people changed over time (MINTEval, Wikipedia articles and repositories) as a log of dated notes.

A version of an article becomes the notes that it adds: passages that the version in front did not hold. So the log holds every
wording that ever stood in the article, with the time at which it came. The source also tells when a passage went away again.
That end is no label of ours and no guess of a model: it is what a store would know that closes old notes without any error.
Questions ask for the state at an earlier version, named by its time ("... as of 2005-02-25 23:54:35 UTC?")."""
from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import numpy as np

from .methods.base import register
from .methods.plain import SumFusion
from .schema import Dialogue, Evidence, Question, Session, Turn, parse_time
from .text import count_tokens, words

ENDS: dict[str, dt.datetime | None] = {}        # turn id -> time at which the passage was removed or changed; None: still there


@dataclass
class Note:
    nid: int
    text: str
    added: int                                   # number of the version
    removed: int | None = None                   # number of the first version without it
    before: int | None = None                    # the note of the version in front that it replaced
    returns: bool = False                        # the same text stood in the article earlier, but not in the version in front


def passages(text: str, limit: int = 200) -> list[str]:
    """Blocks between blank lines and headings; the lines of a block stay together up to `limit` tokens. An edit changes the
    passages of its own block only, so everything else keeps its text from version to version."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n|\n(?==)", text.replace("\r", "")):
        cur: list[str] = []
        size = 0
        for line in (x.strip() for x in block.split("\n")):
            if not line:
                continue
            ws = line.split()
            n = count_tokens(line)
            parts = [line] if n <= limit else [" ".join(ws[a:a + max(1, len(ws) * limit // n)]) for a in range(0, len(ws), max(1, len(ws) * limit // n))]
            for p in parts:
                n = count_tokens(p)
                if cur and size + n > limit:
                    out.append(" ".join(cur))
                    cur, size = [], 0
                cur.append(p)
                size += n
        if cur:
            out.append(" ".join(cur))
    return out


def pair_up(old: Sequence[Note], new: Sequence[str], least: float = 0.5) -> dict[int, Note]:
    """Which removed passage each added one replaced: highest share of common words (Jaccard) first, at least `least`."""
    A, B = [set(words(o.text)) for o in old], [set(words(t)) for t in new]
    s = sorted(((len(a & b) / max(1, len(a | b)), -i, -j) for i, a in enumerate(A) for j, b in enumerate(B)), reverse=True)
    out: dict[int, Note] = {}
    used: set[int] = set()
    for v, i, j in s:
        if v < least:
            break
        if -i not in used and -j not in out:
            used.add(-i)
            out[-j] = old[-i]
    return out


def version_log(texts: Sequence[str], limit: int = 200) -> list[Note]:
    """Notes in the order in which they came. A passage that stands twice in one version is one note."""
    log: list[Note] = []
    live: dict[str, Note] = {}
    seen: set[str] = set()
    for i, t in enumerate(texts):
        now = list(dict.fromkeys(passages(t, limit)))
        gone = [n for x, n in live.items() if x not in set(now)]
        fresh = [x for x in now if x not in live]
        for n in gone:
            n.removed = i
            del live[n.text]
        link = pair_up(gone, fresh)
        for j, x in enumerate(fresh):
            n = Note(len(log), x, i, None, link[j].nid if j in link else None, x in seen)
            log.append(n)
            live[x] = n
            seen.add(x)
    return log


def variants(log: Sequence[Note], n: Note) -> tuple[set[int], set[int]]:
    """(earlier, later) wordings of the same passage, followed through the replacements."""
    after: dict[int, list[int]] = {}
    for x in log:
        if x.before is not None:
            after.setdefault(x.before, []).append(x.nid)
    early, k = set(), n.before
    while k is not None:
        early.add(k)
        k = log[k].before
    late, todo = set(), list(after.get(n.nid, []))
    while todo:
        k = todo.pop()
        late.add(k)
        todo += after.get(k, [])
    return early, late


_norm = lambda t: re.sub(r"\s+", " ", str(t)).strip().lower()                     # noqa: E731


def article(d: dict[str, Any], qs: Sequence[dict[str, Any]]) -> tuple[Dialogue, list[Question], Counter]:
    """One article of the dataset agent's bundle (parse_minteval) as a log of notes, and its questions about earlier versions."""
    title = d["did"].split("/", 1)[1]
    when = [parse_time(s["when"]) for s in d["sessions"]]
    log = version_log([s["turns"][0]["text"] for s in d["sessions"]])
    tid = lambda n: f"{d['did']}|{n.added:03d}#{n.nid}"                           # noqa: E731
    by: dict[int, list[Note]] = {}
    for n in log:
        by.setdefault(n.added, []).append(n)
        ENDS[tid(n)] = when[n.removed] if n.removed is not None else None
    D = Dialogue(d["did"], tuple(Session(f"{i:03d}", when[i], tuple(Turn(tid(n), title, n.text) for n in by[i])) for i in sorted(by)), (title,))
    c = Counter(notes=len(log), replaced=sum(n.before is not None for n in log), returns=sum(n.returns for n in log), removed=sum(n.removed is not None for n in log))
    out = []
    now = max(when).replace(second=59, microsecond=0)
    for q in qs:
        if q["at"] is None or not q["dated_text"] or not q["steps_back"]:
            continue
        c["questions"] += 1
        g = _norm(q["gold"])
        right = [n for n in log if n.added <= q["at"] and (n.removed is None or n.removed > q["at"]) and g in _norm(n.text)]
        if not right or not g:
            c["answer not inside one passage of that version"] += 1
            continue
        early, late = set(), set()
        for n in right:
            a, b = variants(log, n)
            early |= a
            late |= b
        keep = {n.nid for n in right}
        old = [log[k] for k in sorted(early - keep) if g not in _norm(log[k].text)]
        new = [log[k] for k in sorted(late - keep) if g not in _norm(log[k].text) and when[log[k].added] > when[q["at"]]]
        c["answer still in the last version"] += any(n.removed is None for n in log if g in _norm(n.text))
        out.append(Question(q["qid"], d["did"], d["did"], "as of a version", q["dated_text"], now, str(q["gold"]), (str(q["gold"]),),
                            evidence=tuple([Evidence(tid(n)) for n in right] + [Evidence(tid(n), "superseded") for n in old if when[n.added] <= when[q["at"]]] + [Evidence(tid(n), "future") for n in new]),
                            about=when[q["at"]], flags=(f"wordings {1 + len(early | late)}", f"steps back {q['steps_back']}")))
    return D, out, c


def commits(d: dict[str, Any], qs: Sequence[dict[str, Any]], limit: int = 200) -> tuple[Dialogue, list[Question], Counter]:
    """One repository: the first context is a snapshot, each later one the difference of a commit. Notes are the pieces of the
    differences (one file, one place), with the file name in front. No end is known here."""
    title = d["did"].split("/", 1)[1]
    ss, holds = [], {}
    c: Counter = Counter()
    for i, s in enumerate(d["sessions"]):
        text, name, turns = s["turns"][0]["text"], "", []
        pieces = passages(text, limit) if i == 0 else []
        if i:
            for part in re.split(r"(?m)^(?=diff --git |@@ )", text):
                m = re.match(r"diff --git a/(\S+)", part)
                name = m[1] if m else name
                body = part if part.startswith("@@ ") or not m else ""
                if body.strip():
                    pieces += [f"{name} {x}" for x in passages(body.strip(), limit)]
        for j, x in enumerate(pieces):
            turns.append(Turn(f"{d['did']}|{i:03d}#{j}", title, x))
        ss.append(Session(f"{i:03d}", parse_time(s["when"]), tuple(turns)))
        holds[i] = turns
        c["notes"] += len(turns)
    ss.sort(key=lambda s: s.when)
    now = ss[-1].when.replace(second=59, microsecond=0)
    out = []
    for q in qs:
        if q["at"] is None or not q["dated_text"] or not q["steps_back"] or q["flags"] or not q["evidence"]:
            continue
        c["questions"] += 1
        g, i = _norm(q["gold"]), int(q["evidence"][0][0].split("#")[0])
        right = [t for t in holds[i] if g in _norm(t.text)]
        if not right or not g:
            c["answer not inside one piece"] += 1
            continue
        out.append(Question(q["qid"], d["did"], d["did"], "as of a commit", q["dated_text"], now, str(q["gold"]), (str(q["gold"]),),
                            evidence=tuple(Evidence(t.tid) for t in right), about=parse_time(q["as_of"]), flags=(f"steps back {q['steps_back']}",)))
    return Dialogue(d["did"], tuple(ss), (title,)), out, c


def minteval(L: Any, domain: str, limit: int | None = None) -> Iterator[tuple[dict[str, Dialogue], list[Question], dict[str, int]]]:
    """`L`: data/loaders.py. domain: "wiki_revisions" or "github_commits". One article or repository after the other."""
    b = L.parse_minteval(L.read_parquet(L.fetch("minteval_" + domain)), domain)
    by: dict[str, list[dict[str, Any]]] = {}
    for q in b["questions"]:
        if q["qtype"] == "history":
            by.setdefault(q["did"], []).append(q)
    for d in b["dialogues"][:limit]:
        D, Q, c = (article if domain == "wiki_revisions" else commits)(d, by.get(d["did"], []))
        yield {D.did: D}, Q, dict(c)


@register("closed_exactly")
class ClosedExactly(SumFusion):
    """Needs versions.ENDS, the ends that the source itself gives."""

    rule = "similarity + BM25 share over the notes that nothing has replaced or removed until the moment of asking: a store that " \
           "closes old notes on arrival and never errs"
    source = "bound for every rule that closes on arrival"

    def allowed(self, asked_at):
        a, t = super().allowed(asked_at), asked_at.timestamp()
        ok = np.array([(e := ENDS.get(m.tids[0])) is None or e.timestamp() > t for m in self.ix.items], bool)
        return ok if a is None else ok & a


@register("valid_exactly")
class ValidExactly(SumFusion):
    rule = "similarity + BM25 share over the notes that had come and had not been replaced or removed at the time asked about"
    source = "bound: a filter by date over intervals without errors"

    def allowed(self, asked_at):
        t = self.at(asked_at).timestamp()
        return np.array([m.said_at.timestamp() <= t and ((e := ENDS.get(m.tids[0])) is None or e.timestamp() > t) for m in self.ix.items], bool)
