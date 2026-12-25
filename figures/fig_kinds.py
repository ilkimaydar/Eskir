"""Fig. 4: the share of questions that need the old fact, by relation, with the share of old facts that still hold on the day of the change; above them the limits below which closing at once pays, for four
conditions of reading, with their intervals. Drawn anew after the figure reading of 25 December 2026 (MEM-G06): one circle and one tick per relation; the second reading of the need and the software versions
stand in Table S11 and in the text. Data: results/figure_kinds.csv (runs MEM-35, 38b, 41), results/limits.csv (make_revision.py). Usage: python3 -B figs/fig_kinds.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

read = lambda n: list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", n), encoding="utf-8")))      # noqa: E731
f = lambda r, k: 100 * float(r[k])                          # noqa: E731
rows = sorted((r for r in read("figure_kinds.csv") if r["relation"] != "version"), key=lambda r: f(r, "need"))
LIM = {r["name"]: r for r in read("limits.csv")}
limits = [(n, LIM[n]) for n in ("GLM-4.6, year printed", "gpt-4o, 22% past", "gpt-4o, sessions", "GLM-4.6, no dates")]
LEFT, RIGHT = 0.09, 62
fig, ax = fs.new("column", 2.6)
BLUE, RED = fs.SLOTS[0]["color"], fs.SLOTS[3]["color"]
low = len(rows) + 0.35                                      # the first row of the limits
top = low + len(limits) - 0.45
ax.axvspan(LEFT, min(f(r, "limit") for _, r in limits), color=fs.TINT[3], alpha=0.45, lw=0, zorder=0)
for y, r in enumerate(rows):
    ax.plot([LEFT, RIGHT], [y, y], color="#e4e4e4", lw=0.6, zorder=1)
    ax.plot([f(r, "need_lo"), f(r, "need_hi")], [y, y], color=BLUE, lw=1.3, zorder=3)
    ax.plot([f(r, "need")], [y], marker="o", ms=5.2, color=BLUE, mfc=BLUE, mec="white", mew=0.5, zorder=5)
    ax.plot([f(r, "early")] * 2, [y - 0.3, y + 0.3], color=fs.INK, lw=1.6, zorder=6, solid_capstyle="butt")
ax.plot([LEFT, RIGHT], [low - 0.68] * 2, color=fs.AXIS, lw=0.6, zorder=1)
for i, (name, r) in enumerate(limits):
    y, x, a, b = low + i, f(r, "limit"), f(r, "lo"), f(r, "hi")
    ax.plot([x, x], [-0.6, y], color=RED, lw=0.9, ls="-" if float(r["past"]) == 0 else (0, (4, 1.8)), zorder=2, alpha=0.8)
    ax.plot([max(1.3 * LEFT, a), b], [y, y], color=RED, lw=1.0, zorder=3)
    if a < LEFT:                                            # the interval goes on below zero
        ax.plot([1.25 * LEFT], [y], marker="<", ms=4.0, color=RED, mec=RED, zorder=4)
    ax.plot([x], [y], marker="D", ms=4.6, color=RED, mfc=RED, mec="white", mew=0.5, zorder=5)
ax.text(1.35 * LEFT, low + 2.55, "shaded: closing pays\nunder all four limits", ha="left", va="center", fontsize=8, color=fs.INK, linespacing=1.05)
ax.set_xscale("log")
ax.set_xlim(LEFT, RIGHT)
ax.set_xticks([0.1, 0.5, 1, 2, 5, 10, 20, 50], ["0.1", "0.5", "1", "2", "5", "10", "20", "50"])
ax.minorticks_off()
ax.set_ylim(-0.6, top)
ax.set_yticks([*range(len(rows)), *(low + i for i in range(len(limits)))], [*(r["kind"] for r in rows), *(n for n, _ in limits)])
for t in ax.get_yticklabels()[len(rows):]:
    t.set_color(RED)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Percent (log scale)")
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "kinds"), status="final", data=[{"relation": r["relation"], "kind": r["kind"], **{k: r[k] for k in ("early", "early_lo", "early_hi", "need", "need_lo", "need_hi")}} for r in rows]
        + [{"relation": "limit", "kind": n, **dict.fromkeys(("early", "early_lo", "early_hi"), ""), "need": r["limit"], "need_lo": r["lo"], "need_hi": r["hi"]} for n, r in limits],
        alt="Dot plot on a logarithmic axis in percent. Below, ten relations of Wikidata. The share of questions that need the old fact is 25 percent for positions held, 10 for sports teams, 8 for employers and at most 3.6 for schools, owners, parties, "
            "coaches, heads of government, chairs and heads of state. A tick marks the share of changes after which the old fact still holds, 30 percent for positions held and a little above the circle for most others. "
            "Above, four limits below which closing at once pays, each with its interval and a line down through the relations: 38 percent for GLM-4.6 on one-line facts without dates, 25 for gpt-4o on whole sessions, 4.6 for the same with 22 percent of past questions, "
            "with an interval from below zero to 32, and 3 for GLM-4.6 on one-line facts with the year. The area left of the lowest limit is shaded.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "kinds"), [(n, [r["kind"] for r in rows], [f(r, k) for r in rows]) for n, k in (("questions that need the old fact", "need"), ("still holds when the new one begins", "early"))]
    + [("limits", [n for n, _ in limits], [f(r, "limit") for _, r in limits])])
print("ok")
