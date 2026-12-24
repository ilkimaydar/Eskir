"""Fig. 8: predicted against measured change in accuracy, one dot for each memory. Published lists and answers of StaleBench (results/dots.csv, plans PUB2 and PUB2b);
our own runs join when they are back (results/dots_own.csv). Usage: python3 -B figs/fig_predicted.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

R = list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", "dots.csv"), encoding="utf-8")))
fig, ax = fs.new("column", 2.05)
f = lambda r, k: float(r[k])                                # noqa: E731
BLUE, OCHRE = fs.SLOTS[0]["color"], fs.SLOTS[1]["color"]
SETS = [("names in full", lambda r: r["names"] == "full names" and r["study"].endswith("150 facts"), dict(marker="o", ms=4.8, color=BLUE, mfc="white", mec=BLUE, mew=1.0)),
        ("short names, not seen before", lambda r: r["names"] == "short forms", dict(marker="o", ms=5.0, color=BLUE, mfc=BLUE, mec="white", mew=0.5)),
        ("year printed", lambda r: r["print"] == "year printed", dict(marker="s", ms=4.4, color=OCHRE, mfc=OCHRE, mec="white", mew=0.5))]
for name, sel, look in SETS:
    for r in filter(sel, R):
        ax.plot([f(r, "predicted")] * 2, [f(r, "low"), f(r, "high")], color=look["color"], lw=0.7, alpha=0.45, zorder=2)
        ax.plot([f(r, "predicted")], [f(r, "measured")], ls="", zorder=4, **look)
ax.set_xlim(-16, 58)
ax.set_ylim(-16, 58)
ax.axhline(0, color=fs.GRID, lw=0.8, zorder=0)
ax.axvline(0, color=fs.GRID, lw=0.8, zorder=0)
fs.diagonal(ax, text=None)
ax.text(43.5, 36.5, "as predicted", rotation=45, rotation_mode="anchor", ha="left", va="bottom", fontsize=8, color=fs.SOFT)
m = [r for r in R if r["memory"].startswith("Mem0 2.0.11") and r["names"] == "short forms"][0]
fs.note(ax, "Mem0 2.0.11", (f(m, "predicted"), f(m, "measured")), (-14, 36), ha="left")
ax.texts[-1].set_bbox(dict(facecolor="white", edgecolor="none", pad=0.6))     # the line at zero must not run through the name
ax.set_xticks([0, 20, 40])
ax.set_yticks([0, 20, 40])
ax.set_xlabel("Predicted change (points)")
ax.set_ylabel("Measured change (points)")
h = [fs.plt.Line2D([], [], ls="", **k) for _, _, k in SETS]
fig.legend(h, ["names in full", "short names,\nnot seen before", "year printed"], loc="outside right center", ncols=1, handletextpad=0.3, labelspacing=0.7, borderaxespad=0.1, title="Lists with", alignment="left")
used = [r for r in R if any(s(r) for _, s, _ in SETS)]
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "predicted"), status="final", data=used,
        alt="Scatter plot of the measured against the predicted change in accuracy for memories whose answers others published. Most dots lie close to the diagonal, from minus 5 to plus 50 points. The dots for facts whose subjects are named by short forms lie above it by up to 13 points, "
            "and Mem0 2.0.11 lies farthest from it, with a predicted loss of 8 and a measured gain of 15 points. With the year printed all dots lie near zero.")
sys.path.insert(0, HERE)
from series import put                                     # noqa: E402
put(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "predicted"), [(f"{name}, {k}", [str((r["memory"], r["reader"])) for r in R if sel(r)], [f(r, k) for r in R if sel(r)]) for name, sel, _ in SETS for k in ("predicted", "measured")])
print("ok", len(used), "dots")
