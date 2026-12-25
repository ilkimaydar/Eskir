"""Fig. 7: eager against lazy in the small check. Accuracy of marks set on arrival, of the test when asked and of showing all notes against closing at once, with 95 percent intervals, and the change that the
cost model predicts with losses from the development sets. Data: results/eager_lazy.csv (make_eager_lazy.py). Usage: python3 -B figs/fig_eager.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

R = list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "eager_lazy.csv"), encoding="utf-8")))
GROUPS = ["Mark and route", "Test and route", "Show all"]                        # the names of Section 4.3
assert len(R) == 20 and {r["group"] for r in R} == set(GROUPS), "results/eager_lazy.csv has other groups: run make_eager_lazy.py first"
TEAL, OCHRE, GREY = "#04a69a", fs.SLOTS[1]["color"], "#7a7a7a"                    # routing, closing and showing have these colours in Fig. 6 as well
LOOK = {"plain rule": dict(marker="o", ms=5.0, color=TEAL, mfc=TEAL, mec=TEAL, mew=1.0), "language model": dict(marker="o", ms=4.8, color=TEAL, mfc="white", mec=TEAL, mew=1.1), "": dict(marker="s", ms=4.4, color=GREY, mfc=GREY, mec=GREY, mew=0.8)}
OFF = {"plain rule": 0.19, "language model": -0.19, "": 0.0}
fig, ax = fs.new("column", 2.8)
y, ticks, heads = 0.0, [], []
for g in GROUPS:
    heads.append((y, g))
    y -= 1.0
    for s in dict.fromkeys(r["set"] for r in R):
        ticks.append((y, s))
        ax.plot([-84, 70], [y, y], color="#ededed", lw=0.6, zorder=0)
        for r in (x for x in R if x["group"] == g and x["set"] == s):
            v, lo, hi, p = (float(r[k]) for k in ("measured", "lo", "hi", "predicted"))
            q, look = y + OFF[r["router"]], LOOK[r["router"]]
            ax.plot([lo, hi], [q, q], color=look["color"], lw=1.2, zorder=3)
            ax.plot([v], [q], ls="", zorder=4, **look)
            ax.plot([p, p], [q - 0.2, q + 0.2], color=fs.INK, lw=1.3, zorder=5, solid_capstyle="butt")
        y -= 1.0
    y -= 0.25
ax.axvline(0, color=OCHRE, lw=1.2, ls=(0, (5, 1.6)), zorder=1)
ax.set_xlim(-84, 70)
ax.set_ylim(y + 0.8, 0.55)
ax.set_xticks([-75, -50, -25, 0, 25, 50])
ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
for y0, g in heads:
    ax.text(-0.02, y0, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold")
ax.text(1.5, 0.05, "closing at once", ha="left", va="center", fontsize=8, color=fs.INK)
ax.set_xlabel("Accuracy against closing at once (points)")
L = fs.plt.Line2D
h = [L([], [], ls="", **LOOK["plain rule"]), L([], [], ls="", **LOOK["language model"]), L([], [], ls="", marker="|", ms=6.5, color=fs.INK, mew=1.3)]
ax.legend(h, ["plain rule as router", "model as router", "predicted"], loc="upper left", bbox_to_anchor=(0.004, 0.955), handletextpad=-0.1, labelspacing=0.3, borderaxespad=0.1, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.1)
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "eager"), status="final", data=R,
        alt="Dot plot with 95 percent intervals of the accuracy against closing at once, in points, on four sets of questions. Mark and route gains 7 points on the real histories with a plain rule as router, 9 with the larger model, 8 on ValidMem and 7 on Memora, and every interval lies above zero. With the language model as router it gains nothing on the real histories, 7 on ValidMem with an interval that begins at zero, and 14 on Memora. Test and route gives the same values on three sets, but on Memora it loses 58 points with the plain rule and 17 with the model. Show all loses 20 points on the real histories and gains 4 with the larger model, 36 on ValidMem and 16 on Memora. The predicted changes lie near the measured ones for mark and route, and have the right direction for test and route on Memora.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "eager"), [(f"{g}, {k or 'no router'}, {w}", [r["set"] for r in R if r["group"] == g and r["router"] == k], [float(r[w]) for r in R if r["group"] == g and r["router"] == k])
                                  for g in GROUPS for k in LOOK for w in ("measured", "predicted") if any(r["group"] == g and r["router"] == k for r in R)])
print("ok")
