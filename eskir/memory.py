"""A memory of dated notes that can run every design that we compared. The test, the router and the ranking are functions that you give:
a language model, a rule, or a look-up; here lies only what the designs do with their answers.

    replaces(old, new, question)   does the newer note replace the older one? question is None when a note arrives
    about_past(question)           does the question concern the past?
    rank(text, notes)              positions of the notes, best match first (default: words in common, rare words count more)"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Callable, Collection, Sequence


@dataclass(frozen=True)
class Note:
    text: str
    valid: float                                         # from when on its content holds
    recorded: float | None = None                        # when it was written; None: at the same time
    kind: str | None = None                              # kind of fact, for the designs with a list

    @property
    def written(self) -> float:
        return self.valid if self.recorded is None else self.recorded


DESIGNS = {                                              # test on arrival, test when asked, router, list of kinds, marks printed and nothing hidden
    "show all": (False, False, False, False, False), "print marks": (True, False, False, False, True),
    "close at once": (True, False, False, False, False), "close listed kinds": (True, False, False, True, False),
    "mark and route": (True, False, True, False, False), "mark listed kinds and route": (True, False, True, True, False),
    "test when asked": (False, True, False, False, False), "test and route": (False, True, True, False, False)}


def shared_words(text: str, notes: Sequence[Note]) -> list[int]:
    words = [set(re.findall(r"\w+", n.text.lower())) for n in notes]
    seen, ask = Counter(w for s in words for w in s), set(re.findall(r"\w+", text.lower()))
    score = [sum(math.log(1 + len(notes) / seen[w]) for w in s & ask) for s in words]
    return sorted(range(len(notes)), key=lambda i: (-score[i], -notes[i].valid))


class Memory:
    """Memory(design, replaces=..., about_past=..., kinds=...): a list of dated notes that runs one of the designs in DESIGNS.

    replaces(old, new, question)   says whether a note replaces an older one; question is None when the note arrives
    about_past(question)           says whether a question concerns the past (designs with a router)
    kinds                          kinds of fact that have one value at a time (designs with a list)
    near, candidates, tested       how many nearest notes a note is compared with; how many notes a question fetches; how many of them are tested when a question comes
    date                           how the design "print marks" writes the moment behind a replaced note, for example lambda t: time.strftime("%Y-%m-%d", time.gmtime(t))"""

    def __init__(self, design: str = "mark and route", replaces: Callable[[Note, Note, str | None], bool] | None = None, about_past: Callable[[str], bool] | None = None,
                 kinds: Collection[str] | None = None, rank: Callable[[str, Sequence[Note]], Sequence[int]] = shared_words, near: int = 3, candidates: int = 30, tested: int = 20,
                 date: Callable[[float], str] = "{:g}".format):
        if design not in DESIGNS:
            raise ValueError(f"unknown design {design!r}; choose one of: {', '.join(DESIGNS)}")
        self.arrival, self.asked, self.router, self.listed, self.printed = DESIGNS[design]
        if (self.arrival or self.asked) and replaces is None:
            raise ValueError(f"{design!r} needs the function replaces(old, new, question)")
        if self.router and about_past is None:
            raise ValueError(f"{design!r} needs the function about_past(question)")
        if self.listed and kinds is None:
            raise ValueError(f"{design!r} needs the list of kinds that have one value at a time")
        self.design, self.replaces, self.about_past, self.kinds, self.rank = design, replaces, about_past, kinds, rank
        self.near, self.candidates, self.tested, self.date = near, candidates, tested, date
        self.notes: list[Note] = []
        self.marked: dict[int, tuple[float, float]] = {}                 # position of a replaced note -> (replaced from, known since)

    def arrive(self, note: Note) -> list[Note]:
        """Appends the note; designs that test on arrival compare it with its nearest earlier notes. Returns the notes that it marks."""
        if not isinstance(note, Note):
            raise TypeError("arrive takes a Note, for example Note('Ada works for the city library', valid=2019)")
        hit = []
        if self.arrival:
            for i in list(self.rank(note.text, self.notes))[:self.near] if self.notes else []:
                old = self.notes[i]
                if i not in self.marked and (old.valid, old.written) < (note.valid, note.written) and self.replaces(old, note, None) and (not self.listed or old.kind in self.kinds):
                    self.marked[i] = (note.valid, note.written)
                    hit.append(old)
        self.notes.append(note)
        return hit

    def ask(self, question: str, k: int = 10, now: float = math.inf) -> list[Note]:
        """The notes that the reading model gets, the oldest first. now: what was written later is not known yet. "print marks" hides nothing: behind the text of a replaced note stands "(replaced on ...)", the
        moment from which the first note that replaced it holds."""
        known = [i for i, n in enumerate(self.notes) if n.written <= now]
        some = [self.notes[i] for i in known]
        found = [known[j] for j in list(self.rank(question, some))[:self.candidates]] if known else []
        hidden = {i for i in found if i in self.marked and self.marked[i][1] <= now} if self.arrival else set()
        if self.asked:
            for i in found[:self.tested]:
                later = [j for j in found if (self.notes[j].valid, self.notes[j].written) > (self.notes[i].valid, self.notes[i].written)]
                close = [later[q] for q in list(self.rank(self.notes[i].text, [self.notes[j] for j in later]))[:self.near]] if later else []
                if any(self.replaces(self.notes[i], self.notes[j], question) for j in close):
                    hidden.add(i)
        marks = hidden if self.printed else set()
        if self.printed or self.router and hidden and self.about_past(question):
            hidden = set()
        shown = [replace(self.notes[i], text=f"{self.notes[i].text} (replaced on {self.date(self.marked[i][0])})") if i in marks else self.notes[i] for i in found if i not in hidden]
        return sorted(shown[:k], key=lambda n: (n.valid, n.written))
