"""The routers of amendment 3 (PLAN_SEALED_AMENDMENT_3.md, points a and b). With the day: the frozen prompt of the router with one line changed, "Question: ..." becomes "Question (asked on DATE): ...", the line of the pair test when asked.
Without the day: the frozen prompt. The two rules need no model."""
from qtime.judge import KIND, kind_messages
from router_rules import date_rule, word_rule

LINE, DATED = "Question: {ask}", "Question (asked on {asked}): {ask}"
assert KIND.count(LINE) == 1
KIND_DAY = KIND.replace(LINE, DATED)


def with_day(question: str, asked: str) -> str: return KIND_DAY.format(ask=" ".join(question.split()), asked=asked)
def without_day(question: str) -> str: return kind_messages(question)[0]["content"]


def record(question: str, asked: str, day: float, no_day: float) -> dict:
    """what is stored for every question; a score above 0, and a rule that says False, read it as a question about the present"""
    return {"text": question, "asked": asked, "with the day": day, "without the day": no_day, "date rule": date_rule(question), "word rule": word_rule(question)}


def readers(x: dict, past: bool) -> dict:
    """router -> the question is read as one about the present"""
    return {"with the day": x["with the day"] > 0, "without the day": x["without the day"] > 0, "date rule": not x["date rule"], "word rule": not x["word rule"], "told": not past}
