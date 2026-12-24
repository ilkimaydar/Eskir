"""Fig. 7: what an outdated note beside the current one costs reading models and what a missing note costs them, from answers that others published and from our own
reading. Data: results/losses.csv. Usage: python3 -B figs/fig_losses.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

R = list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "losses.csv"), encoding="utf-8")))
GROUPS = [("turns of dialogues", "dialogue turns"), ("whole sessions", "whole sessions"), ("short facts", "short facts"), ("one-line facts", "one-line facts")]
rows = []
for g, name in GROUPS:
    for m, d in dict.fromkeys((r["model"], r["dates"]) for r in R if r["list"] == g):
        rows.append((g, name, m, d))
fig, axs = fs.new("column", 2.1, 1, 2, sharey=True)
BLUE = fs.SLOTS[0]["color"]
y = 0.0
ticks, last = [], None
for g, name, m, d in rows[::-1]:
    if last is not None and last != g:
        y += 0.45
    for ax, k in zip(axs, ("outdated", "missing")):
        r = [x for x in R if (x["model"], x["list"], x["dates"], x["loss"]) == (m, g, d, k)][0]
        v, lo, hi = (100 * float(r[c]) for c in ("value", "lo", "hi"))
        ax.plot([lo, hi], [y, y], color=BLUE, lw=1.3, zorder=3)
        ax.plot([v], [y], marker="o", ms=5.0, color=BLUE, mfc=BLUE if d != "no" else "white", mec=BLUE, mew=1.1, zorder=4)
        ax.plot([-9, 100], [y, y], color="#ededed", lw=0.6, zorder=0)
    ticks.append((y, m + ("" if g != "one-line facts" else ", year" if d == "year" else ", no date"), g))
    last = g
    y += 1.0
top = y - 0.35
for g, name in GROUPS:
    ys = [t[0] for t in ticks if t[2] == g]
    axs[1].text(103, max(ys) + 0.52, name, ha="right", va="center", fontsize=8, color=fs.SOFT)
for ax, letter, t in zip(axs, "ab", ("outdated note", "missing note")):
    fs.panel(ax, letter, t)
    ax.axvline(0, color=fs.SOFT, lw=0.8, zorder=1)
    ax.set_xlim(-10, 104)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, top + 0.45)
axs[0].set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
fig.supxlabel("Accuracy lost (points, lower is better)", fontsize=8.5)
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "losses"), status="trial" if any(r["status"] == "trial" for r in R) else "final", data=R,
        alt="Two panels of dots with 95 percent intervals. Left, the accuracy that an outdated note beside the current one costs: 12 points for Qwen3-1.7B on turns of dialogues, 18 for gpt-4o on whole sessions, 34 for Qwen3-1.7B but 6 and 7 for gpt-4o-mini and gpt-4o on short facts, "
            "and for GLM-4.6 and Qwen2.5-14B on one-line facts 37 and 41 without dates but 3 and under 1 with the year. Right, the accuracy that a missing note costs: 33 points for Qwen3-1.7B on dialogues and 32 on short facts, 53 for gpt-4o on sessions, 57 and 60 for the two GPT models on short facts, and 58 to 96 on one-line facts.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "losses"), [(f"{k} note, {w}", *zip(*[(str((r["model"], r["list"])), 100 * float(r["value"])) for r in R if r["loss"] == k and (r["dates"] != "no") == (w == "dates")])) for k in ("outdated", "missing") for w in ("dates", "no dates")])
print("ok")
