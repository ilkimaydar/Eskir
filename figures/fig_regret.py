"""Fig. 6: what fixed designs, the choice by the cost model and routing gain or lose against the better of closing at once and showing all, over the share of past
questions; published answers of gpt-4o, losses from one half of the questions, score on the other. Data: results/regret.csv (make_regret.py). Usage: python3 -B figs/fig_regret.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

R = list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "regret.csv"), encoding="utf-8")))
get = lambda k: ([100 * float(r["past_share"]) for r in R if r["design"] == k], [-float(r["regret"]) for r in R if r["design"] == k])      # noqa: E731
fig, ax = fs.new("column", 1.95)
BLUE, OCHRE, GREY = fs.SLOTS[0]["color"], fs.SLOTS[1]["color"], "#7a7a7a"
ax.axhline(0, color=fs.SOFT, lw=1.0, zorder=2)
LME = 100 * 17 / 78                                         # share of past questions among the update questions of LongMemEval
ax.axvline(LME, color=fs.SOFT, lw=0.8, ls=(0, (1, 1.6)), zorder=1)
for k, look in (("always close", dict(color=OCHRE, ls=(0, (5, 1.6)), lw=1.4)), ("always show", dict(color=GREY, ls="-", lw=1.4)), ("routing, errors 0 and 0", dict(color="#04a69a", ls=(0, (1.2, 1.2)), lw=1.5)),
                ("routing, errors 0.2 and 0.2", dict(color="#04a69a", ls=(0, (6, 1.5, 1.2, 1.5)), lw=1.3)), ("chosen by the model", dict(color=BLUE, ls="-", lw=2.0, marker="o", ms=3.6, mec="white", mew=0.4))):
    x, y = get(k)
    ax.plot(x, y, zorder=5 if k == "chosen by the model" else 3, clip_on=True, **look)
ax.set_xlim(0, 100)
ax.set_ylim(-19, 16.5)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_yticks([-15, -10, -5, 0, 5, 10])
fs.grid(ax, "y")
ax.set_xlabel("Past questions (%)")
ax.set_ylabel("Gain over the better fixed\ndesign (points, higher is better)")
T = dict(fontsize=8, va="center", linespacing=1.05)
ax.text(48, 11.7, "route, no errors", ha="left", color="#037c73", **T)
ax.text(53, -7.6, "route, one\nerror in five", ha="left", color="#037c73", **T)
ax.text(7.6, -14.6, "always\nshow", ha="left", color=fs.SOFT, **T)
end = -get("always close")[1][-1]
ax.text(50.5, -15.2, f"always close,\ndown to \u2212{end:.0f}", ha="left", color=OCHRE, **T)
ax.text(LME + 1.2, 14.9, "LongMemEval", ha="left", color=fs.SOFT, **T)
ax.text(100, -3.3, "chosen by the\ncost model", ha="right", color=BLUE, **T)
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "regret"), status="final", data=R, alt="Line chart over the share of past questions. Zero is the better of closing at once and showing all notes. Always showing loses 18 points without past questions and nothing from about 40 percent on. Always closing loses nothing up to 10 percent "
        "and more than 15 points from 45 percent on, down to 57 points if every question concerns the past. A dotted line marks the 22 percent of LongMemEval. The design chosen by the cost model stays within 5 points of zero, with its largest loss at a quarter. Routing without errors gains up to 12 points near a quarter, and routing with one error in five gains between about 10 and 55 percent and loses elsewhere.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "regret"), [(k, [v / 100 for v in get(k)[0]], get(k)[1]) for k in ("always close", "always show", "routing, errors 0 and 0", "routing, errors 0.2 and 0.2", "chosen by the model")])
print("ok")
