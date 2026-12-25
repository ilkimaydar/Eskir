"""Fig. 2: what hiding an old note gains over showing everything, as a function of the share of past questions. Straight lines of the cited cost-loss
model, drawn with the constants of two readers that others counted on the same benchmark (results/published_readers.csv). Usage: python3 -B figs/fig_model.py"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

rows = list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "published_readers.csv"), encoding="utf-8")))
fs.register("close at once", "mark and route", "test when asked", "test and route")
fig, axs = fs.new("column", 1.95, 1, 2, sharey=True)
data = []
TEAL = "#04a69a"                                            # routing without errors has this colour and these dots in Fig. 6, too
for ax, r, letter in zip(axs, rows, "ab"):
    b, c, pi = float(r["b"]), float(r["c"]), float(r["pi"])
    x = np.linspace(0, 1, 201)
    close, wait = 100 * ((1 - x) * b - x * c), 100 * (1 - x) * b
    ax.axhline(0, color=fs.SOFT, lw=1.0, zorder=2)
    ax.fill_between(x, np.maximum(close, 0), wait, color=fs.TINT[2], lw=0, zorder=1)
    s = fs.SLOTS[1]
    ax.plot(x, close, color=s["color"], ls=s["ls"], lw=1.4, zorder=3)
    ax.plot(x, wait, color=TEAL, ls=(0, (1.2, 1.2)), lw=1.8, zorder=4)
    ax.set_ylim(-34, 24)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50", "" if letter == "a" else "100"])
    ax.set_yticks([-30, -20, -10, 0, 10, 20])
    ax.plot([pi, pi], [-34, 24], color=fs.INK, lw=0.8, ls=(0, (1, 1.6)), zorder=2)
    g_close, g_wait = 100 * ((1 - pi) * b - pi * c), 100 * (1 - pi) * b
    ax.plot([pi], [g_close], marker="s", ms=4.4, color=s["color"], mec="white", mew=0.6, zorder=6)
    ax.plot([pi], [g_wait], marker="o", ms=4.8, color=TEAL, mec="white", mew=0.6, zorder=6)
    fs.panel(ax, letter, r["reader"])
    ax.set_xlabel("Past questions (%)")
    data += [{"reader": r["reader"], "source": r["source"], "b": b, "c": c, "share_that_looks_back": pi, "gain_close_at_once": round(g_close, 3), "gain_wait": round(g_wait, 3)}]
a, g = axs
b0, c0 = float(rows[0]["b"]), float(rows[0]["c"])
a.plot([b0 / (b0 + c0)], [0], marker="o", ms=5.2, mfc="white", mec=fs.INK, mew=1.1, zorder=7)
t0 = b0 / (b0 + c0)
a.plot([t0 + 0.03, 0.465], [-1.2, -8.6], color=fs.SOFT, lw=0.6, zorder=3)
a.text(0.475, -9.6, "threshold", fontsize=8, va="center", ha="left")
a.set_ylabel("Gain over showing all\n(points, higher is better)")
T = dict(fontsize=8, va="center", linespacing=1.05)
a.text(0.98, 16.5, "wait for\nthe question", ha="right", **T)
a.text(0.30, 4.6, "value\nof waiting", ha="left", color=fs.SOFT, **T)
a.text(0.985, -4.0, "show all", ha="right", **T)
a.text(0.66, -20, "close\nat once", ha="left", **T)
g.text(0.98, 3.4, "wait: nothing to gain", ha="right", **T)
g.text(0.42, -18, "close\nat once", ha="left", **T)
axs[1].get_xticklabels()[0].set_ha("left")
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "model"), data=data, status="final", alt="Two small charts of the gain over showing all notes against the share of past questions. For gpt-4o the line of closing at once starts at 18 points and falls below zero at a quarter, which is the threshold; the line of waiting "
        "for the question starts at the same point and falls to zero only when all questions concern the past; at the share of the benchmark, 22 percent, waiting gains 14 points and closing about three. For Gemini 3.6 Flash waiting gains nothing and closing loses.")
print("ok", data)
