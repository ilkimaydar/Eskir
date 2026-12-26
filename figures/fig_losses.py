"""Fig. 3: what an outdated note beside the current one costs reading models and what a missing note costs them, from answers that others published and from our own
reading. The heads of the groups stand in the list of names (figure reading of 25 December 2026, MEM-G01). Data: results/losses.csv. Usage: python3 -B figs/fig_losses.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

R = list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "losses.csv"), encoding="utf-8")))
GROUPS = [("turns of dialogues", "Dialogue turns"), ("whole sessions", "Whole sessions"), ("short facts", "Short facts"), ("one-line facts", "One-line facts")]
fig, axs = fs.new("column", 2.78, 1, 2, sharey=True)
BLUE = fs.SLOTS[0]["color"]
y, ticks, heads = 0.0, [], []
for g, name in GROUPS:                                      # from top to bottom: the head of a group, then its rows
    heads.append((y, name))
    y -= 1.0
    for m, d in dict.fromkeys((r["model"], r["dates"]) for r in R if r["list"] == g):
        for ax, k in zip(axs, ("outdated", "missing")):
            r = [x for x in R if (x["model"], x["list"], x["dates"], x["loss"]) == (m, g, d, k)][0]
            v, lo, hi = (100 * float(r[c]) for c in ("value", "lo", "hi"))
            ax.plot([-9, 100], [y, y], color="#ededed", lw=0.6, zorder=0)
            ax.plot([lo, hi], [y, y], color=BLUE, lw=1.3, zorder=3)
            ax.plot([v], [y], marker="o", ms=5.0, color=BLUE, mfc=BLUE if d != "no" else "white", mec=BLUE, mew=1.1, zorder=4)
        # which note is missing in (b): the older one of a changed pair (c), the only one (c0) or the current one (c1); the three losses share one axis
        loss = r"$c_1$" if g == "one-line facts" else r"$c_0$" if m.startswith("gpt") and g == "short facts" else r"$c$"
        axs[1].text(2.5, y, loss, ha="left", va="center", fontsize=8, color=fs.SOFT, zorder=5)
        ticks.append((y, m + ("" if g != "one-line facts" else ", year" if d == "year" else ", no date")))
        y -= 1.0
    y -= 0.15
for ax, letter, t in zip(axs, "ab", ("outdated note", "missing note")):
    fs.panel(ax, letter, t)
    ax.axvline(0, color=fs.SOFT, lw=0.8, zorder=1)
    ax.set_xlim(-10, 104)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + 0.65, 0.5)
axs[0].set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
for y0, name in heads:
    axs[0].text(-0.055, y0 - 0.1, name, transform=axs[0].get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold")
fig.supxlabel("Accuracy lost (points, lower is better)", fontsize=8.5)
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "losses"), status="trial" if any(r["status"] == "trial" for r in R) else "final", data=R,
        alt="Two panels of dots with 95 percent intervals, rows in four groups by the form of the notes, all from lists of dated notes but where the row says no date. Left, the accuracy that an outdated note beside the current one costs: on turns of dialogues 12 points for Qwen3-1.7B, 2 for Qwen3-8B and 5 for phi-4, 18 for gpt-4o on whole sessions, on short facts 34 for Qwen3-1.7B, under 1 for Qwen3-8B and phi-4, and 6 and 7 for gpt-4o-mini and gpt-4o, "
            "and for GLM-4.6 and Qwen2.5-14B on one-line facts 37 and 41 without dates but 3 and under 1 with the year. Right, the accuracy that a missing note costs: on dialogues 33, 24 and 60 points for the three models, 53 for gpt-4o on sessions, on short facts 32, 49 and 62 for the three models and 57 and 60 for the two GPT models, and 58 to 96 on one-line facts.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "losses"), [(f"{k} note, {w}", *zip(*[(str((r["model"], r["list"])), 100 * float(r["value"])) for r in R if r["loss"] == k and (r["dates"] != "no") == (w == "dates")])) for k in ("outdated", "missing") for w in ("dates", "no dates")])
print("ok")
