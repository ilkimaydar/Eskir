"""Fig. 7: eager against lazy with two larger models. Accuracy of marks set on arrival, of the test when asked, of showing all notes and of showing all with printed marks against closing at once, with
95 percent intervals, and the change that the cost model predicts with losses from the development sets. Data: results/large_eager.csv (make_large.py). Usage: python3 -B figs/fig_eager.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

R = list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "large_eager.csv"), encoding="utf-8")))
GROUPS = [("mark and route", "Mark and route"), ("test and route", "Test and route"), ("show all", "Show all"), ("show all, marks printed", "Show all, print marks")]      # the names of Section 4.3
SETS = [("real", "Real histories"), ("validmem", "ValidMem"), ("memora", "Memora")]
MODELS = [("q8b", "Qwen3-8B"), ("phi4", "phi-4")]
assert len(R) == 36 and {r["design"] for r in R} == {g for g, _ in GROUPS}, "results/large_eager.csv has other groups: run make_large.py first"
TEAL, OCHRE, GREY, BLUE = "#04a69a", fs.SLOTS[1]["color"], "#7a7a7a", fs.SLOTS[0]["color"]      # routing, closing and showing have these colours in Fig. 6 as well
LOOK = {"date rule": dict(marker="o", ms=4.8, color=TEAL, mfc=TEAL, mec=TEAL, mew=1.0), "model": dict(marker="o", ms=4.6, color=TEAL, mfc="white", mec=TEAL, mew=1.1),
        "show all": dict(marker="s", ms=4.2, color=GREY, mfc=GREY, mec=GREY, mew=0.8), "show all, marks printed": dict(marker="D", ms=4.2, color=BLUE, mfc=BLUE, mec=BLUE, mew=0.8)}
OFF = {"date rule": 0.2, "model": -0.2, "": 0.0}
fig, axs = fs.new("column", 3.2, 1, 2, sharey=True)
LEFT = -24                                                 # values further left are drawn as arrows with their number
for ax, (m, title), letter in zip(axs, MODELS, "ab"):
    y, ticks, heads = 0.0, [], []
    for g, name in GROUPS:
        heads.append((y, name))
        y -= 1.0
        for s, sn in SETS:
            ticks.append((y, sn))
            ax.plot([LEFT, 27], [y, y], color="#ededed", lw=0.6, zorder=0)
            for r in (x for x in R if (x["model"], x["design"], x["set"]) == (m, g, s)):
                v, lo, hi = (float(r[k]) for k in ("value", "lo", "hi"))
                q, look = y + OFF[r["router"]], LOOK[r["router"] or g]
                if v < LEFT:
                    ax.plot([LEFT + 1.2], [q], ls="", zorder=4, **{**look, "marker": "<"})
                    if r["router"] == "date rule":
                        ax.text(LEFT + 3.6, y + (0.32 if m == "phi4" else 0.0), f"{v:.0f}".replace("-", "\u2212"), ha="left", va="center", fontsize=8, color=fs.INK)
                    continue
                ax.plot([max(lo, LEFT), hi], [q, q], color=look["color"], lw=1.2, zorder=3)
                ax.plot([v], [q], ls="", zorder=4, **look)
                if r["predicted"]:
                    ax.plot([float(r["predicted"])] * 2, [q - 0.2, q + 0.2], color=fs.INK, lw=1.2, zorder=5, solid_capstyle="butt")
            y -= 1.0
        y -= 0.2
    fs.panel(ax, letter, title)
    ax.axvline(0, color=OCHRE, lw=1.2, ls=(0, (5, 1.6)), zorder=1)
    ax.set_xlim(LEFT, 27)
    ax.set_ylim(y + 0.75, 0.55)
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
axs[0].set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
for y0, g in heads:
    axs[0].text(-0.04, y0, g, transform=axs[0].get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold")
fig.supxlabel("Accuracy against closing at once (points)", fontsize=8.5)
L = fs.plt.Line2D
h = [L([], [], ls="", **LOOK["date rule"]), L([], [], ls="", **LOOK["model"]), L([], [], ls="", marker="|", ms=6.5, color=fs.INK, mew=1.3)]
fig.legend(h, ["plain rule as router", "model as router", "predicted"], loc="outside upper center", ncols=3, handletextpad=0.0, columnspacing=1.2, frameon=False, borderpad=0.0)
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "eager"), status="final", data=R,
        alt="Two panels, Qwen3-8B and phi-4, with dots and 95 percent intervals of the accuracy against closing at once, in points, on three sets of questions. With a plain rule as router, mark and route gains 11 and 14 points on the real histories, 8 and 15 on ValidMem and 3 and 9 on Memora. With the model as router it gains 3 and 13, 0 and 6, and 3 and 10 points. Test and route gives the same values on the real histories, less on ValidMem, and on Memora it loses 58 and 64 points with the plain rule. Showing all notes gains 10 and 13, 10 and 16, and 3 and 14 points. Showing all notes with printed marks gains most, 14 and 18, 11 and 17, and 16 and 19 points. The predicted changes lie near the measured ones.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "eager"), [(f"{g}, {k or 'no router'}, {m}, {w}", [r["set"] for r in R if (r["design"], r["router"], r["model"]) == (g, k, m)], [float(r[w]) for r in R if (r["design"], r["router"], r["model"]) == (g, k, m)])
                                  for m, _ in MODELS for g, _ in GROUPS for k in ("date rule", "model", "") for w in ("value", "predicted")
                                  if any((r["design"], r["router"], r["model"]) == (g, k, m) for r in R) and not (g == "show all, marks printed" and w == "predicted")])
print("ok")
