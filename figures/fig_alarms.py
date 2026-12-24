"""Similarity: how many ordinary turns one similarity rule closes, in three sets as they are and with the sessions of different people mixed. Data:
results/closing_alarms.csv (from the run MEM-31, bands are 95 percent intervals over histories). Usage: python3 -B figs/fig_alarms.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

R = [r for r in csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "closing_alarms.csv"), encoding="utf-8")) if r["turns_counted"] == "ordinary" and float(r["threshold"]) <= 0.8]
OWN, MIX = dict(color=fs.INK, ls="-", marker="o", lw=1.5), dict(color="#6f6f6f", ls=(0, (4, 1.6)), marker="s", lw=1.4)
fig, axs = fs.new("column", 1.75, 1, 3, sharey=True)
for ax, letter, s, show in ((axs[0], "a", "LoCoMo", (("0", OWN), ("1", MIX))), (axs[1], "b", "RUMBA", (("0", OWN), ("1", MIX))), (axs[2], "c", "LongMemEval", (("0", MIX),))):
    for m, look in show:
        r = sorted((x for x in R if x["set"] == s and x["mixed"] == m), key=lambda x: float(x["threshold"]))
        x, y, lo, hi = ([float(v["threshold"]) for v in r], *([100 * float(v[k]) for v in r] for k in ("share", "low", "high")))
        ax.fill_between(x, lo, hi, color=look["color"], alpha=0.16, lw=0, zorder=2)
        ax.plot(x, y, ms=3.6, mec="white", mew=0.5, zorder=4, label=f"{s} {m}", **look)
    fs.panel(ax, letter, s)
    ax.set_xlim(0.48, 0.82)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8], ["0.5", "", "0.7", ""])
    ax.set_yscale("log")
    ax.set_ylim(0.09, 110)
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    fs.grid(ax, "y")
axs[1].set_xlabel("similarity from which a turn closes the older one")
axs[0].set_ylabel("ordinary turns closed (%)")
T = dict(fontsize=8, va="center", linespacing=1.05)
axs[0].text(0.815, 48, "one pair", ha="right", **T)
axs[0].text(0.50, 5.0, "people\nmixed", ha="left", **T)
axs[1].text(0.815, 14, "one person", ha="right", **T)
axs[1].text(0.50, 0.42, "people\nmixed", ha="left", **T)
axs[2].text(0.815, 14, "mixed\nby design", ha="right", **T)
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "alarms"), status="final", data=[{k: r[k] for k in ("set", "mixed", "threshold", "share", "low", "high", "turns", "histories")} for r in R],
        alt="Three line charts of the share of ordinary turns that a similarity rule closes, over its threshold from 0.5 to 0.8. At 0.6 LoCoMo loses 41 percent of its ordinary turns, and 18 percent if the sessions of different people are mixed. "
            "RUMBA loses 7 percent, and 1 percent if mixed. LongMemEval, whose histories are mixed by design, loses 2 percent.")
print("ok")
