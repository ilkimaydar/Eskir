"""Eskir: decide whether a memory of dated notes should hide an outdated note, and when.

    from eskir import Reader, Rates, foretell, choose, threshold  the cost model of the manuscript
    from eskir import Memory, Note                                a small memory that can run every design of our experiments
    from eskir import conformal_cut                               a cut with a promised limit on lost notes
Needs numpy only."""
from .design import Choice, choose, count_rates, foretell, may_close, may_mark, threshold
from .limit import critical_score, threshold as conformal_cut              # noqa: E402
from .memory import DESIGNS, Memory, Note, shared_words
from .waiting import Costs as Reader, Rates, border, bound, end_adds, gains, needs_older, question_adds, value

__version__ = "0.1.0"
__all__ = ["Reader", "Rates", "foretell", "choose", "Choice", "count_rates", "threshold", "may_close", "may_mark", "bound", "value", "border", "gains", "needs_older", "question_adds", "end_adds", "Memory", "Note", "DESIGNS", "shared_words",
           "conformal_cut", "critical_score"]
