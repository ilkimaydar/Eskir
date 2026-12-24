"""Who decides that a new fact replaces an old one. The update rules of updates.py ask; one of these answers.

The published systems ask differently:
  Call("edge", new, old)   Graphiti: one new fact against numbered old facts -> duplicates, contradictions
  Call("batch", new, old)  Mem0 1.x: all new facts of a session against numbered old memories -> list of operations
  Call("pair", new, old)   MemFSM: one new fact against one old fact -> True if they contradict each other
  Call("life", new, [])    MemFSM: one new fact -> number of days for which it probably holds
  Call("type", new, [])    Fortunate Recall: all new facts of a session -> category, slot, date, confidence of each
`KeyedDecider` needs no language model; `ModelDecider` sends the published prompts to the open model; `LabelDecider`
answers from the evidence labels (an upper bound: perfect detection, same update rule).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .schema import Memory
from .text import words


@dataclass
class Call:
    kind: str                       # "edge", "batch", "pair", "life" or "type"
    new: list[Memory]
    old: list[Memory]
    n_related: int = 0              # edge: the first n_related entries of `old` are duplicate candidates


@dataclass
class EdgeAnswer:
    duplicates: list[int] = field(default_factory=list)
    contradicted: list[int] = field(default_factory=list)


@dataclass
class Op:
    event: str                      # ADD, UPDATE, DELETE, NONE
    text: str = ""
    old: int = -1                   # index into Call.old (UPDATE, DELETE, NONE)
    new: int = -1                   # index into Call.new it came from (ADD, UPDATE); -1 if unknown


LIFE_DAYS = {"HOURS": 1, "DAYS": 3, "WEEKS": 14, "MONTHS": 90, "YEARS": 365}      # MemFSM's table


def norm(s: str) -> str:
    return " ".join(words(s))


def key_of(m: Memory) -> tuple[str, str] | None:
    """(subject, attribute) after normalisation, order of the words of the attribute ignored; None if missing."""
    a = " ".join(sorted(set(words(m.fact.get("attribute", "").replace("_", " ")))))
    s = norm(m.fact.get("subject", ""))
    return (s, a) if a else None


class KeyedDecider:
    """Deterministic: the same normalised (subject, attribute) with another value is a contradiction."""

    name = "keyed"

    def answer(self, calls: Sequence[Call]) -> list[Any]:
        how = {"edge": self._edge, "batch": self._batch, "life": lambda c: 10 ** 6,
               "type": lambda c: [{"category": "OTHER", "slot_key": key_of(m), "confidence": 0.9} for m in c.new],
               "pair": lambda c: self.relation(c.new[0], c.old[0]) == "change"}
        return [how[c.kind](c) for c in calls]

    @staticmethod
    def relation(new: Memory, old: Memory) -> str:
        k = key_of(new)
        if k is None or k != key_of(old):
            return "none"
        same = norm(new.fact.get("value", "")) == norm(old.fact.get("value", ""))
        return "same" if same else "change"

    def _edge(self, c: Call) -> EdgeAnswer:
        r = [self.relation(c.new[0], o) for o in c.old]
        return EdgeAnswer([i for i, x in enumerate(r) if x == "same" and i < c.n_related],
                          [i for i, x in enumerate(r) if x == "change"])

    def _batch(self, c: Call) -> list[Op]:
        ops: list[Op] = []
        used: set[int] = set()
        for j, n in enumerate(c.new):
            r = [self.relation(n, o) for o in c.old]
            ch = [i for i, x in enumerate(r) if x == "change" and i not in used]
            if "same" in r:
                ops.append(Op("NONE", old=r.index("same"), new=j))
            elif ch:
                newest = max(ch, key=lambda i: c.old[i].said_at)
                used.add(newest)
                ops.append(Op("UPDATE", n.text, newest, j))
                for i in ch:
                    if i != newest:
                        used.add(i)
                        ops.append(Op("DELETE", old=i, new=j))
            else:
                ops.append(Op("ADD", n.text, new=j))
        return ops


class LabelDecider(KeyedDecider):
    """Perfect detection from labels: `pairs` holds (turn id of the new statement, turn id of the old one)."""

    name = "labels"

    def __init__(self, pairs: set[tuple[str, str]]) -> None:
        self.pairs = pairs

    def relation(self, new: Memory, old: Memory) -> str:          # type: ignore[override]
        return "change" if any((a, b) in self.pairs for a in new.tids for b in old.tids) else "none"


# ------------------------------------------------------------------------------------------- reading model output
def first_json(s: str) -> Any:
    """The first complete JSON object or array in a model's output (code fences, prefixes and tails ignored);
    None if there is none. Trailing commas are repaired."""
    s = re.sub(r"```(?:json)?", "", s)
    for m in re.finditer(r"[\[{]", s):
        depth, instr, esc = 0, False, False
        for j in range(m.start(), len(s)):
            ch = s[j]
            if instr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    instr = False
                continue
            if ch == '"':
                instr = True
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
                if depth == 0:
                    t = s[m.start():j + 1]
                    for u in (t, re.sub(r",\s*([\]}])", r"\1", t)):
                        try:
                            return json.loads(u, strict=False)
                        except json.JSONDecodeError:
                            pass
                    break
    return None


def all_objects(s: str) -> list[dict[str, Any]]:
    """Every flat JSON object in the text: rescues the finished entries of a list that was cut off."""
    out = []
    for m in re.finditer(r"\{[^{}]*\}", s):
        try:
            o = json.loads(re.sub(r",\s*}", "}", m.group(0)), strict=False)
            if isinstance(o, dict):
                out.append(o)
        except json.JSONDecodeError:
            continue
    return out


class ModelDecider:
    """Sends the published prompts to an open model (llm.py engine with cache). Unreadable output means no change,
    as in the original code; such cases are counted in `bad`."""

    name = "model"

    def __init__(self, engine, prompts: dict[str, str], new_edge: int = 120, new_batch: int = 1200) -> None:
        self.engine, self.prompts = engine, prompts
        self.new = {"edge": new_edge, "batch": new_batch,    # Mem0's answer repeats every memory it was shown
                    "pair": 5, "life": 10, "type": 900}      # as published; "type": about 60 tokens for each fact
        self.calls = self.bad = 0
        self.by_kind: dict[str, int] = {}
        self.words: dict[str, int] = {}                      # words in the prompts, by kind

    def answer(self, calls: Sequence[Call]) -> list[Any]:
        out: list[Any] = [None] * len(calls)
        self.calls += len(calls)
        for kind, msg, read in (("edge", self._edge_msgs, self._edge_read), ("batch", self._batch_msgs, self._batch_read),
                                ("pair", self._pair_msgs, lambda c, o: "YES" in o.upper()),
                                ("life", self._life_msgs, self._life_read), ("type", self._type_msgs, self._type_read)):
            ix = [i for i, c in enumerate(calls) if c.kind == kind]
            if ix:
                self.by_kind[kind] = self.by_kind.get(kind, 0) + len(ix)
                ms = [msg(calls[i]) for i in ix]
                self.words[kind] = self.words.get(kind, 0) + sum(len(x["content"].split()) for m in ms for x in m)
                for i, o in zip(ix, self.engine.chat(ms, max_new=self.new[kind])):
                    out[i] = read(calls[i], o)
        return out

    def _edge_msgs(self, c: Call) -> list[dict[str, str]]:
        ex = [{"idx": i, "fact": m.text} for i, m in enumerate(c.old[:c.n_related])]
        iv = [{"idx": c.n_related + i, "fact": m.text} for i, m in enumerate(c.old[c.n_related:])]
        u = (self.prompts["graphiti_resolve_user"].replace("<<EXISTING>>", str(ex)).replace("<<CANDIDATES>>", str(iv))
             .replace("<<NEW>>", c.new[0].text))
        return [{"role": "system", "content": self.prompts["graphiti_resolve_system"]}, {"role": "user", "content": u}]

    def _edge_read(self, c: Call, out: str) -> EdgeAnswer:
        o = first_json(out)
        if not isinstance(o, dict):
            self.bad += 1
            return EdgeAnswer()

        def ints(key: str, hi: int) -> list[int]:
            v = o.get(key) or []
            v = v if isinstance(v, list) else [v]
            return sorted({int(x) for x in v if str(x).lstrip("-").isdigit() and 0 <= int(x) < hi})
        return EdgeAnswer(ints("duplicate_facts", c.n_related), ints("contradicted_facts", len(c.old)))

    def _pair_msgs(self, c: Call) -> list[dict[str, str]]:
        u = self.prompts["memfsm_conflict"].replace("<<A>>", c.old[0].text).replace("<<B>>", c.new[0].text)
        return [{"role": "user", "content": u}]

    def _life_msgs(self, c: Call) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.prompts["memfsm_halflife"].replace("<<TEXT>>", c.new[0].text)}]

    @staticmethod
    def _life_read(c: Call, out: str) -> int:
        return next((d for w, d in LIFE_DAYS.items() if w in out.upper()), 90)

    def _type_msgs(self, c: Call) -> list[dict[str, str]]:
        fs = "\n".join(f"{i}. {m.text}" for i, m in enumerate(c.new, 1))
        return [{"role": "user", "content": self.prompts["fortunate_type"].replace("<<DATE>>", c.new[0].said_at.strftime("%Y-%m-%d")).replace("<<FACTS>>", fs)}]

    def _type_read(self, c: Call, out: str) -> list[dict[str, Any]]:
        """One dict per fact; a fact without a readable entry gets none of the fields: it is only added."""
        o = first_json(out)
        rows = [r for r in (o if isinstance(o, list) else all_objects(out)) if isinstance(r, dict)]
        self.bad += not rows
        at = {str(r.get("n")): r for r in rows}
        return [at.get(str(i), {}) for i in range(1, len(c.new) + 1)]

    def _batch_msgs(self, c: Call) -> list[dict[str, str]]:
        old = [{"id": str(i), "text": m.text} for i, m in enumerate(c.old)]
        mem = self.prompts["mem0_update_old"].replace("<<OLD>>", str(old)) if old else self.prompts["mem0_update_empty"]
        u = (self.prompts["mem0_update"].replace("<<MEMORY>>", mem)
             .replace("<<FACTS>>", str([m.text for m in c.new])))
        return [{"role": "user", "content": u}]

    def _batch_read(self, c: Call, out: str) -> list[Op]:
        o = first_json(out)
        rows = o.get("memory") if isinstance(o, dict) else o if isinstance(o, list) else None
        if not isinstance(rows, list):
            rows = [r for r in all_objects(out) if "event" in r]
            if not rows:
                self.bad += 1
                return []
        ops = []
        for r in rows:
            if not isinstance(r, dict) or not str(r.get("text") or "").strip():
                continue
            ev, txt, i = str(r.get("event", "")).upper(), str(r["text"]).strip(), str(r.get("id", ""))
            old = int(i) if i.isdigit() and int(i) < len(c.old) else -1
            if ev == "ADD":
                ops.append(Op("ADD", txt, new=self._closest(txt, c.new)))
            elif ev in ("UPDATE", "DELETE") and old >= 0:
                ops.append(Op(ev, txt, old, self._closest(txt, c.new)))
        return ops

    @staticmethod
    def _closest(txt: str, new: list[Memory]) -> int:
        """Which new fact a rewritten text came from: the largest word overlap (provenance only)."""
        a = set(words(txt))
        sc = [len(a & set(words(n.text))) / max(1, len(set(words(n.text)))) for n in new]
        return max(range(len(new)), key=lambda j: sc[j]) if new else -1
