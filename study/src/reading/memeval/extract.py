"""Facts from sessions by an open model: one call per distinct session, kept in a file, shared by all fact stores."""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Iterable, Sequence

from .conflicts import all_objects, first_json
from .schema import Session
from .text import count_tokens, segments

FIELDS = ("subject", "attribute", "value", "fact", "valid_from", "valid_to", "turn")


def load_prompts(folder: str | None = None) -> dict[str, str]:
    d = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith((".txt", ".json")):
            with open(os.path.join(d, f), encoding="utf-8") as h:
                out[f.rsplit(".", 1)[0]] = h.read()
    return out


def prompts_hash(p: dict[str, str]) -> dict[str, str]:
    return {k: hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in p.items()}


def session_text(s: Session, cut_assistant: int = 200, cut_other: int = 600, whole: int = 5000) -> str:
    """Numbered turns; long turns are cut at a sentence end (assistant turns earlier, they are mostly advice). If the
    session is still longer than `whole` tokens, both limits shrink until it fits: no prompt may exceed the context."""
    while True:
        lines = []
        for i, t in enumerate(s.turns):
            lim = cut_assistant if t.speaker.lower() == "assistant" else cut_other
            x = segments(" ".join(t.text.split()), max(lim, 10))[0]
            lines.append(f"[{i}] {t.speaker}: {x}")
        out = "\n".join(lines)
        if count_tokens(out) <= whole or cut_other < 20:
            return out
        cut_assistant, cut_other = int(cut_assistant * 0.7), int(cut_other * 0.7)


class FactStore:
    """`facts_of(session)` for Shared. `fill` runs the model over all sessions that are still missing."""

    def __init__(self, prompts: dict[str, str], path: str | None = None, max_facts: int = 12,
                 cut_assistant: int = 200) -> None:
        self.prompt, self.path, self.max, self.cut = prompts["facts_extract"], path, max_facts, cut_assistant
        self.d: dict[str, list[dict[str, Any]]] = {}
        self.unreadable = 0
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        k, v = json.loads(line)
                        self.d[k] = v
                    except (json.JSONDecodeError, ValueError):
                        continue

    @staticmethod
    def key(s: Session) -> str:
        h = hashlib.sha256(json.dumps([s.when.isoformat(), [[t.speaker, t.text] for t in s.turns]],
                                      ensure_ascii=False).encode())
        return h.hexdigest()[:20]

    def messages(self, s: Session) -> list[dict[str, str]]:
        u = (self.prompt.replace("<<DATE>>", s.when.strftime("%Y-%m-%d (%A)")).replace("<<MAX>>", str(self.max))
             .replace("<<SESSION>>", session_text(s, self.cut)))
        return [{"role": "user", "content": u}]

    def parse(self, out: str, n_turns: int) -> list[dict[str, Any]]:
        o = first_json(out)
        rows = o if isinstance(o, list) else all_objects(out)      # a list that was cut off keeps its whole entries
        if not rows and out.strip() not in ("", "[]"):
            self.unreadable += 1
        good, seen = [], set()
        for r in rows:
            if not isinstance(r, dict) or not str(r.get("fact") or "").strip():
                continue
            f = {k: r.get(k) for k in FIELDS}
            f["fact"] = " ".join(str(f["fact"]).split())
            try:
                f["turn"] = int(f["turn"])
            except (TypeError, ValueError):
                f["turn"] = None
            if f["turn"] is not None and not 0 <= f["turn"] < n_turns:
                f["turn"] = None
            if f["fact"].lower() not in seen and count_tokens(f["fact"]) <= 120:
                seen.add(f["fact"].lower())
                good.append(f)
        return good[:self.max]

    def fill(self, engine, sessions: Iterable[Session], max_new: int = 900, log: Callable[[str], None] = print,
             chunk: int = 2000) -> int:
        todo: dict[str, Session] = {}
        for s in sessions:
            k = self.key(s)
            if k not in self.d:
                todo.setdefault(k, s)
        ks = sorted(todo, key=lambda k: sum(len(t.text) for t in todo[k].turns))
        for a in range(0, len(ks), chunk):
            part = ks[a:a + chunk]
            outs = engine.chat([self.messages(todo[k]) for k in part], max_new=max_new)
            rows = [(k, self.parse(o, len(todo[k].turns))) for k, o in zip(part, outs)]
            self.d.update(rows)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            log(f"facts: {a + len(part)} of {len(ks)} new sessions, {sum(len(v) for _, v in rows)} facts, "
                f"{self.unreadable} unreadable outputs so far")
        return len(ks)

    def put(self, s: Session, facts: Sequence[dict[str, Any]]) -> None:
        self.d[self.key(s)] = [dict(f) for f in facts]

    def __call__(self, s: Session) -> list[dict[str, Any]]:
        k = self.key(s)
        if k not in self.d:
            raise KeyError(f"no facts were extracted for session {s.sid}")
        return self.d[k]
