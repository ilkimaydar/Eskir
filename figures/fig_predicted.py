"""Fig. 5: predicted against measured change in accuracy, two circles for each memory (one for each form of the names), squares for three rules read by two models with the year printed. Published lists and
answers of StaleBench (results/dots.csv, plans PUB2 and PUB2b). Whole column width, legend inside where no point lies (figure reading of 25 December 2026, MEM-G04). Usage: python3 -B figs/fig_predicted.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

R = list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "dots.csv"), encoding="utf-8")))
fig, ax = fs.new("column", 2.5)
f = lambda r, k: float(r[k])                                # noqa: E731
BLUE, OCHRE = fs.SLOTS[0]["color"], fs.SLOTS[1]["color"]
SETS = [("names in full", lambda r: r["names"] == "full names" and r["study"].endswith("150 facts"), dict(marker="o", ms=4.8, color=BLUE, mfc="white", mec=BLUE, mew=1.0)),
        ("short names, not seen before", lambda r: r["names"] == "short forms", dict(marker="o", ms=5.0, color=BLUE, mfc=BLUE, mec="white", mew=0.5)),
        ("year printed", lambda r: r["print"] == "year printed", dict(marker="s", ms=4.4, color=OCHRE, mfc=OCHRE, mec="white", mew=0.5))]
X, Y = (-14, 50), (-16, 57)
ax.axhline(0, color=fs.GRID, lw=0.8, zorder=0)
ax.axvline(0, color=fs.GRID, lw=0.8, zorder=0)
ax.plot([X[0], X[1]], [X[0], X[1]], color=fs.SOFT, lw=0.9, zorder=1)
for name, sel, look in SETS:
    for r in filter(sel, R):
        assert X[0] <= f(r, "predicted") <= X[1] and Y[0] <= f(r, "low") and f(r, "high") <= Y[1], r      # nothing is cut off
        ax.plot([f(r, "predicted")] * 2, [f(r, "low"), f(r, "high")], color=look["color"], lw=0.8, alpha=0.45, zorder=2)
        ax.plot([f(r, "predicted")], [f(r, "measured")], ls="", zorder=4, **look)
m = [r for r in R if r["memory"].startswith("Mem0 2.0.11") and r["names"] == "short forms"][0]
fs.note(ax, "Mem0 2.0.11", (f(m, "predicted"), f(m, "measured")), (-12.5, 34), ha="left")
ax.texts[-1].set_bbox(dict(facecolor="white", edgecolor="none", pad=0.6))     # the line at zero must not run through the name
ax.set_xlim(*X)
ax.set_ylim(*Y)
ax.set_xticks([0, 20, 40])
ax.set_yticks([0, 20, 40])
ax.set_xlabel("Predicted change (points)")
ax.set_ylabel("Measured change (points)")
L = fs.plt.Line2D
h = [L([], [], ls="", **k) for _, _, k in SETS] + [L([], [], color=fs.SOFT, lw=0.9)]
ax.legend(h, ["full names", "short names", "year printed", "measured = predicted"], loc="lower right", handlelength=1.3, handletextpad=0.5, labelspacing=0.35, borderaxespad=0.2)
used = [r for r in R if any(s(r) for _, s, _ in SETS)]
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "predicted"), status="final", data=used,
        alt="Scatter plot of the measured against the predicted change in accuracy for memories whose answers others published. Each of the 14 memories has two circles, one for full and one for short names. The circles for full names lie close to the line of equal values, with measured changes from 2 to 43 points, and "
            "most of those for short names lie up to 13 points above it. Mem0 2.0.11 lies farthest from it, with a predicted loss of 8 and a measured gain of 15 points. With the year printed all six squares lie near zero.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "predicted"), [(f"{name}, {k}", [str((r["memory"], r["reader"])) for r in R if sel(r)], [f(r, k) for r in R if sel(r)]) for name, sel, _ in SETS for k in ("predicted", "measured")])
print("ok", len(used), "dots")
