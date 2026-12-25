"""Routers without a model, written from the words of the second referee (a note of ours, supplement S2, new paragraph), not from his code. True: the question concerns the past.
date rule   the question names a year, a month with a day or a year, or a full date
word rule   the date rule, or one of the words was, were, did, had, used to, previous, previously, before, former, formerly, earlier, original, originally, initial, initially, first, last time"""
import re

MONTH = "January February March April May June July August September October November December".split()
_M = "(?:" + "|".join(MONTH) + ")"
DATE = re.compile(rf"(?<!\d)(?:1[89]|20)\d\d(?!\d)|\b{_M}\s+\d{{1,4}}\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_M}\b|\b\d{{1,2}}[./]\d{{1,2}}[./]\d{{2,4}}\b", re.I)
WORDS = re.compile(r"\b(?:was|were|did|had|used to|previous|previously|before|former|formerly|earlier|original|originally|initial|initially|first|last time)\b", re.I)


def date_rule(q: str) -> bool: return bool(DATE.search(q))
def word_rule(q: str) -> bool: return bool(DATE.search(q) or WORDS.search(q))
