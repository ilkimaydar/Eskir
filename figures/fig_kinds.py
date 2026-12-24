"""The shares of questions that need the old fact, by relation, in two readings, with the share of old facts that still hold on the day of the change as the upper end; above them the
limits below which closing at once pays, for four conditions of reading, with their intervals. Data: results/figure_kinds.csv (runs MEM-35, 38b, 41, 33), results/limits.csv
(make_revision.py). Usage: python3 -B figs/fig_kinds.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

read = lambda n: list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", n), encoding="utf-8")))      # noqa: E731
R, LIM = read("figure_kinds.csv"), read("limits.csv")
f = lambda r, k: 100 * float(r[k])                          # noqa: E731
soft = [r for r in R if r["relation"] == "version"][0]
rows = sorted((r for r in R if r["relation"] != "version"), key=lambda r: f(r, "need")) + [soft]
LIM = {r["name"]: r for r in LIM}
limits = [(n, LIM[n]) for n in ("GLM-4.6, year printed", "gpt-4o, 22% past", "gpt-4o, sessions", "GLM-4.6, no dates")]
LEFT = 0.12
fig, ax = fs.new("column", 2.7)
BLUE, RED = fs.SLOTS[0]["color"], fs.SLOTS[3]["color"]
for y, r in enumerate(rows):
    ax.plot([LEFT, 100], [y, y], color="#ededed", lw=0.6, zorder=0)
    if r["need"]:
        ax.plot([f(r, "any"), f(r, "early")], [y, y], color="#c9c9c9", lw=2.6, solid_capstyle="butt", zorder=1)
        for k, face, size in (("any", "white", 4.6), ("need", BLUE, 5.2)):
            ax.plot([max(LEFT, f(r, k + "_lo")), f(r, k + "_hi")], [y, y], color=BLUE, lw=0.9, zorder=3)
            ax.plot([f(r, k)], [y], marker="o", ms=size, color=BLUE, mfc=face, mec=BLUE if face == "white" else "white", mew=1.1 if face == "white" else 0.5, zorder=5 if k == "need" else 4)
    ax.plot([f(r, "early")] * 2, [y - 0.27, y + 0.27], color=fs.INK, lw=1.5, zorder=4, solid_capstyle="butt")
low = len(rows) + 0.35                                      # the first row of the limits
ax.plot([LEFT, 100], [low - 0.68] * 2, color=fs.AXIS, lw=0.6, zorder=0)
for i, (name, r) in enumerate(limits):
    y, x, a, b = low + i, f(r, "limit"), f(r, "lo"), f(r, "hi")
    ax.plot([x, x], [-0.6, y], color=RED, lw=0.8, ls="-" if float(r["past"]) == 0 else (0, (4, 1.8)), zorder=2, alpha=0.75)
    ax.plot([max(1.25 * LEFT, a), b], [y, y], color=RED, lw=1.0, zorder=3)
    if a < LEFT:                                            # the interval goes on below zero
        ax.plot([1.22 * LEFT], [y], marker="<", ms=4.0, color=RED, mec=RED, zorder=4)
    ax.plot([x], [y], marker="D", ms=4.6, color=RED, mfc=RED, mec="white", mew=0.5, zorder=5)
ax.set_xscale("log")
ax.set_xlim(LEFT, 110)
ax.set_xticks([0.2, 1, 5, 20, 100], ["0.2", "1", "5", "20", "100"])
ax.minorticks_off()
ax.set_ylim(-0.6, low + len(limits) - 0.45)
ax.set_yticks([*range(len(rows)), *(low + i for i in range(len(limits)))], [*(r["kind"] for r in rows), *(n for n, _ in limits)])
for t in ax.get_yticklabels()[len(rows):]:
    t.set_color(RED)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Share of questions that need the old fact (%)")
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "kinds"), status="final", data=[{"relation": r["relation"], "kind": r["kind"], **{k: r[k] for k in ("early", "early_lo", "early_hi", "need", "need_lo", "need_hi", "any", "any_lo", "any_hi")}} for r in rows]
        + [{"relation": "limit", "kind": n, **dict.fromkeys(("early", "early_lo", "early_hi"), ""), "need": r["limit"], "need_lo": r["lo"], "need_hi": r["hi"], **dict.fromkeys(("any", "any_lo", "any_hi"), "")} for n, r in limits],
        alt="Dot plot on a logarithmic axis. Below, ten relations of Wikidata and supported software versions. The share of questions that need exactly the old fact is 25 percent for positions held, 10 for sports teams, 8 for employers and at most 3.6 for schools, owners, parties, "
            "coaches, heads of government, chairs and heads of state. If any value that holds is accepted, the shares fall to 12, 4.5 and 3.5 percent and below 2. The share of old facts that still hold on the day of the change is a little higher, 30 percent for positions held, and 82 percent for "
            "supported versions. Above, four limits below which closing at once pays, each with its interval and a line down through the relations: 38 percent for GLM-4.6 on one-line facts without dates, 25 for gpt-4o on whole sessions, 4.6 for the same with 22 percent of past questions, "
            "with an interval from below zero to 32, and 3 for GLM-4.6 on one-line facts with the year.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "kinds"), [(n, [r["kind"] for r in rows if r[k]], [f(r, k) for r in rows if r[k]]) for n, k in (("only the old fact counts", "need"), ("any valid value", "any"), ("still holds when the new one begins", "early"))]
    + [("limits", [n for n, _ in limits], [f(r, "limit") for _, r in limits])])
print("ok")
