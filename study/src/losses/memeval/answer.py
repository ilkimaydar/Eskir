"""From retrieved memories to the prompt: one context builder, one budget, dates always shown."""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .schema import Memory, Question
from .text import count_tokens


@dataclass
class Context:
    text: str
    used: list[Memory] = field(default_factory=list)      # in the order of the text
    tokens: int = 0
    intervals: bool = False


def day(t: dt.datetime | None) -> str:
    return "?" if t is None else t.strftime("%Y-%m-%d")


def line(m: Memory, stamp: bool = True) -> str:
    """`[2023-05-25 Thu] user: ...` or, for stores that keep validity, `[said 2023-05-25; valid from .. to ..] ...`."""
    txt = " ".join(m.text.split())
    if m.show == "interval":
        return f"[said {day(m.said_at)}; valid from {day(m.valid_from)} to " \
               f"{day(m.valid_to) if m.valid_to else 'present'}] {txt}"
    who = f"{m.speaker}: " if m.speaker.lower() in ("user", "assistant") and not m.fact else ""
    return f"[{m.said_at.strftime('%Y-%m-%d %a')}] {who}{txt}"


class Ranking(list):
    """A ranked list in which a filter has marked places as hidden. The context builder needs both, see build_context."""

    def __init__(self, ranked: Iterable[Memory], hidden: Iterable[int] = ()) -> None:
        super().__init__(ranked)
        self.hidden = frozenset(hidden)

    def visible(self) -> list[Memory]:
        return [m for i, m in enumerate(self) if i not in self.hidden]


def build_context(ranked: Sequence[Memory], budget: int, k: int, cache: dict[int, tuple[str, int]] | None = None) -> Context:
    """Take memories in rank order until k are used or the next one does not fit (it is skipped, smaller ones may
    still fit), then print them oldest first. Identical lines are used once. `cache` keeps the printed lines of one
    ranking when several contexts are cut from it.
    If places are hidden (class Ranking), the memories that the unfiltered context shows and that are not hidden stay in
    it; only the room that hiding made is filled, in rank order. So hiding one memory never pushes out another one."""
    hidden = getattr(ranked, "hidden", frozenset())
    cache = {} if cache is None else cache

    def take(places: Iterable[int], used: list[int]) -> list[int]:
        size, seen = sum(cache[i][1] for i in used), {cache[i][0] for i in used}
        for i in places:
            if len(used) >= k or budget - size < 11:      # no printed line has fewer tokens
                break
            if i not in cache:
                x = line(ranked[i])
                cache[i] = (x, count_tokens(x) + 1)
            s, n = cache[i]
            if s in seen or size + n > budget:
                continue
            seen.add(s)
            used.append(i)
            size += n
        return used
    at = take(range(len(ranked)), [])
    if hidden:
        stay = [i for i in at if i not in hidden]
        at = take([i for i in range(len(ranked)) if i not in hidden and i not in stay], stay)
    used = sorted((ranked[i] for i in at), key=lambda m: (m.said_at, m.mid))
    return Context("\n".join(line(m) for m in used), used, sum(cache[i][1] for i in at), any(m.show == "interval" for m in used))


def messages(q: Question, ctx: Context, prompts: dict[str, str], style: str = "answer_short",
             as_of: bool = False) -> list[dict[str, str]]:
    """`as_of` puts the asked time into the question itself (replay of a past moment)."""
    date = q.asked_at.strftime("%Y-%m-%d (%A)")
    text = q.text if not as_of else f"As of {q.asked_at.strftime('%Y-%m-%d')}: {q.text}"
    mem = ctx.text or "(no memories)"
    if style == "answer_short":
        p = prompts["answer_short"]
        if ctx.intervals:
            p = p.replace("Use only these memories.", prompts["answer_interval_note"].strip() + "\nUse only these memories.")
        u = p.replace("<<MEMORIES>>", mem).replace("<<DATE>>", date).replace("<<QUESTION>>", text)
    elif style in ("answer_longmemeval_direct", "answer_longmemeval_steps"):
        a, b, c, d = prompts[style].split("{}")
        u = a + mem + b + date + c + text + d
    else:
        raise KeyError(style)
    return [{"role": "user", "content": u.strip()}]


def range_messages(question: str, asked_at: dt.datetime, prompts: dict[str, str]) -> list[dict[str, str]]:
    """LongMemEval's prompt for a date range, with its ten examples."""
    p = json.loads(prompts["time_range_longmemeval"])
    m = [{"role": "system", "content": p["system_prompt"]}]
    for d, x, y in p["examples"]:
        m += [{"role": "user", "content": p["user_prompt"].format(d, x)}, {"role": "assistant", "content": y}]
    return m + [{"role": "user", "content": p["user_prompt"].format(asked_at.strftime("%Y/%m/%d (%a) %H:%M"), question)}]


def read_range(out: str, asked_at: dt.datetime) -> tuple[dt.datetime, dt.datetime] | None:
    """As in the original: unreadable output or a start on the day of the question means no range."""
    from .conflicts import first_json
    o: Any = first_json(out)
    try:
        a = dt.datetime.strptime(str(o["start"]).strip(), "%Y/%m/%d")
        b = dt.datetime.strptime(str(o["end"]).strip(), "%Y/%m/%d")
    except (TypeError, KeyError, ValueError):
        return None
    if a.date() == asked_at.date() or b < a:
        return None
    return a, b
