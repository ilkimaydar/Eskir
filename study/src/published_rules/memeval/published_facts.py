"""Facts that another study wrote, in the place of the shared extraction: the finished stores of Fortunate Recall for LongMemEval
(arXiv 2609.10413, Zenodo record 20067778, CC BY 4.0). GPT-4.1-mini wrote one store per question from the same histories that we use,
about 400 facts each, with category, slot (subject, attribute), confidence and whether a later fact switched it off.

    data = json.load(open("longmemeval_s_cleaned.json")); D, Q = longmemeval(data)
    stores = fetch_stores([q.did for q in Q], "fr_stores.json.gz")         # range requests into the public archive, nothing is run
    facts = PublishedFacts(D, data, stores)                                # facts(session), as FactStore
    decider = PublishedTypes(facts)                                        # the key rule; for Fortunate Recall its own categories and slots

A rule on these facts needs no language model of ours, and the facts do not depend on our extraction."""
from __future__ import annotations

import collections
import datetime as dt
import gzip
import io
import json
import os
import time
import urllib.request
import zipfile
from typing import Any, Callable, Iterable, Mapping, Sequence

from .conflicts import KeyedDecider
from .datasets import lme_time
from .schema import Dialogue, Session
from .text import words

URL = "https://zenodo.org/records/20067778/files/anon_repo.zip?download=1"
ENTRY = ("id", "text", "category", "slot", "active", "supersedes", "confidence", "day", "session", "retracted", "event", "numeric")


class Web(io.RawIOBase):
    """A file on the web, read in blocks by range requests; stops at `limit` bytes."""

    def __init__(self, url: str, limit: int = 400_000_000, block: int = 1 << 17) -> None:
        self.url, self.limit, self.block, self.pos, self.read_bytes = url, limit, block, 0, 0
        self.got: collections.OrderedDict[int, bytes] = collections.OrderedDict()
        r = self._ask("bytes=0-0")
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        r.read()

    def _ask(self, rng: str) -> Any:
        for wait in (2, 5, 10, 20, 40, 0):
            try:
                return urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": rng, "User-Agent": "memeval"}), timeout=60)
            except OSError as e:
                if not wait:
                    raise
                print("again after", repr(e)[:120])
                time.sleep(wait)
        raise OSError(rng)

    def blocks_of(self, n: int) -> None:
        self.block = n
        self.got.clear()

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, n: int, how: int = 0) -> int:
        self.pos = {0: n, 1: self.pos + n, 2: self.size + n}[how]
        return self.pos

    def _part(self, i: int) -> bytes:
        if i not in self.got:
            a = i * self.block
            b = min(a + self.block, self.size) - 1
            if self.read_bytes + b - a > self.limit:
                raise OSError("limit of traffic reached")
            with self._ask(f"bytes={a}-{b}") as r:
                d = r.read()
            if len(d) != b - a + 1:
                raise OSError("short answer")
            self.got[i] = d
            self.read_bytes += len(d)
            while len(self.got) * self.block > 40_000_000:
                self.got.popitem(last=False)
        return self.got[i]

    def readinto(self, buf: Any) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        i, o = divmod(self.pos, self.block)
        d = self._part(i)[o:o + n]
        buf[:len(d)] = d
        self.pos += len(d)
        return len(d)


def fetch_stores(qids: Iterable[str], path: str, part: str = "longmemeval_s_banks", url: str = URL, log: Callable[[str], None] = print) -> dict[str, list[list[Any]]]:
    """{question id: entries, each a list in the order of ENTRY}, without the copies of assistant turns. Kept in `path`."""
    S: dict[str, list[list[Any]]] = json.load(gzip.open(path, "rt", encoding="utf-8")) if os.path.exists(path) else {}
    want = [q for q in dict.fromkeys(qids) if q not in S]
    if want:
        t, w = time.time(), Web(url)
        z = zipfile.ZipFile(io.BufferedReader(w, 1 << 16))
        F = {x.filename.rsplit("/", 1)[-1][:-5]: x for x in z.infolist() if f"/frbank_artifacts/{part}/" in x.filename and x.filename.endswith(".json")}
        found = sorted((F[q].header_offset, q) for q in want if q in F)
        if found:
            need = sum(F[q].compress_size for _, q in found)
            w.blocks_of(1 << 20 if found[-1][0] - found[0][0] < 2 * need else 1 << 17)
        for _, q in found:
            E = json.loads(z.read(F[q]))["entries"]
            S[q] = [[e.get("id"), e.get("text", ""), e.get("category", "OTHER"), e.get("slot_key"), int(bool(e.get("is_active", True))), e.get("supersedes"), e.get("confidence"), str(e.get("created_at"))[:10], e.get("source_session"),
                     int(bool(e.get("is_retracted"))), str(e.get("event_time"))[:10] if e.get("event_time") else None, int(bool(e.get("numeric_value")))] for e in (E.values() if isinstance(E, dict) else E) if not str(e.get("id")).startswith("raw_")]
        with gzip.open(path + ".new", "wt", encoding="utf-8") as f:
            json.dump(S, f, ensure_ascii=False)
        os.replace(path + ".new", path)
        log(f"published stores: {len(found)} of {len(want)} found, {sum(len(S[q]) for _, q in found)} facts, {w.read_bytes / 1e6:.0f} MB in {time.time() - t:.0f} s")
    return S


def place(m: Any) -> tuple[str, str]:
    """Where a memory made from a published fact stands: session, number in the session, time of the session."""
    return m.mid, m.said_at.isoformat()


class PublishedFacts:
    """facts(session) -> facts in the form of FactStore, with the source turn found by shared words. `entry` gives the source entry
    of a memory (its slot, whether it was switched off, ...)."""

    def __init__(self, D: Mapping[str, Dialogue], records: Sequence[Mapping[str, Any]], stores: Mapping[str, Sequence[Sequence[Any]]]) -> None:
        self.d: dict[tuple[str, dt.datetime], list[dict[str, Any]]] = {}
        self.e: dict[tuple[str, str], dict[str, Any]] = {}
        self.count: collections.Counter[str] = collections.Counter()
        for x in records:
            did = x["question_id"]
            if did not in stores or did not in D:
                continue
            order = sorted(range(len(x["haystack_dates"])), key=lambda i: (lme_time(x["haystack_dates"][i]), i))           # as datasets.longmemeval
            at = dict(zip(order, D[did].sessions))
            by: dict[int, list[dict[str, Any]]] = {}
            for r in stores[did]:
                e = dict(zip(ENTRY, r))
                by.setdefault(int(e["session"] or 0), []).append(e)
            self.count["stores"] += 1
            for i, s in at.items():
                if (s.sid, s.when) in self.d:
                    self.count["sessions in two stores"] += 1
                    continue
                self.put(s, by.get(i, []))

    def put(self, s: Session, entries: Sequence[Mapping[str, Any]]) -> None:
        W, rows = [set(words(t.text)) for t in s.turns], []
        for e in entries:
            w = set(words(e["text"]))
            hit = [len(w & x) for x in W]
            best = hit.index(max(hit)) if hit and max(hit) > 0 else None
            slot = e["slot"] if isinstance(e["slot"], (list, tuple)) and len(e["slot"]) == 2 else ("user", "")
            self.count.update({"facts": 1, "facts whose day is not the day of the session": e["day"] != s.when.date().isoformat(), "facts without a turn": best is None})
            self.e[f"{s.sid}/f{len(rows)}", s.when.isoformat()] = dict(e)
            rows.append({"fact": e["text"], "subject": str(slot[0]), "attribute": str(slot[1]), "value": e["text"], "valid_from": e["event"], "turn": best})
        self.d[s.sid, s.when] = rows

    def __call__(self, s: Session) -> list[dict[str, Any]]:
        return self.d.get((s.sid, s.when), [])

    def entry(self, m: Any) -> dict[str, Any]:
        return self.e[place(m)]


class PublishedTypes(KeyedDecider):
    """The key rule on the published slots; the categories, slots and confidences of Fortunate Recall for its own rule (used with
    dedup=False, because the published stores are already free of near copies by their own embedding model)."""

    name = "published"

    def __init__(self, facts: PublishedFacts) -> None:
        self.facts = facts

    def answer(self, calls: Sequence[Any]) -> list[Any]:
        def types(c: Any) -> list[dict[str, Any]]:
            E = [self.facts.entry(m) for m in c.new]
            return [{"category": e["category"], "slot_key": e["slot"], "confidence": e["confidence"], "event_time": e["event"], "is_retracted": bool(e["retracted"]), "has_numeric_value": bool(e["numeric"])} for e in E]
        out = super().answer([c for c in calls if c.kind != "type"])
        rest = iter(out)
        return [types(c) if c.kind == "type" else next(rest) for c in calls]


def as_published(s: Any, runner: Any, engine: Any = None, log: Any = None) -> dict[str, dict[str, Any]]:
    """Provider for Bench.contexts: the same ranking of the same facts, without those that the published run had switched off. Second
    row: they stay for questions with one of the seven words that open them in its LongMemEval script."""
    from .answer import Ranking
    from .methods.typed import OPENS
    out: dict[str, dict[str, Any]] = {"Fortunate Recall, its own decisions": {}, "Fortunate Recall, its own decisions, word list": {}}
    if not isinstance(runner.facts, PublishedFacts):
        return {}
    groups: dict[Any, list[Any]] = {}
    for q in s.Q:
        groups.setdefault((q.did, len(runner.history(q, s.protocol))), []).append(q)
    from .methods import build
    for (did, n), qs in groups.items():
        m = build("hybrid@fact", runner.shared())
        m.ingest(runner.D[did].sessions[:n])
        for q in qs:
            m.sh.question = q
            R = m.retrieve(q.text, q.asked_at, 100)
            off = {i for i, x in enumerate(R) if not runner.facts.entry(x)["active"]}
            for k, open_ in zip(out, (False, any(w in q.text.lower() for w in OPENS))):
                out[k][q.qid] = Ranking(R, set() if open_ else off)
    return out
