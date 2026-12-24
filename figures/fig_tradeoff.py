"""Fig. 5: what a memory hides and what it leaves standing if it closes one kind after the other, on the dated questions about Wikidata.
Data: results/closing_tradeoff.csv and results/closing_questions.csv (run MEM-38b). Usage: python3 -B figs/fig_tradeoff.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs                                       # noqa: E402

read = lambda n: list(csv.DictReader(open(os.path.join(HERE, "..", "results_eskir", "tables", n), encoding="utf-8")))      # noqa: E731
C, Q = read("closing_tradeoff.csv"), {r["rule"]: r for r in read("closing_questions.csv")}
LOOK = {"list of kinds": dict(color="#6f6f6f", ls=(0, (5, 1.6)), marker="s"), "both values": dict(color=fs.SLOTS[0]["color"], ls="-", marker="o"), "wait some months": dict(color="#7a7a7a", ls=(0, (1.2, 1.2)), marker="^")}
fig, ax = fs.new("column", 2.15)
for name in ("wait some months", "list of kinds", "both values"):
    r = sorted((x for x in C if x["rule"] == name), key=lambda x: float(x["outdated"]))
    x, y, lo, hi = ([100 * float(v[k]) for v in r] for k in ("outdated", "lost", "lost_lo", "lost_hi"))
    s = LOOK[name]
    if name != "wait some months":
        ax.fill_between(x, lo, hi, color=s["color"], alpha=0.14, lw=0, zorder=1)
    ax.plot(x, y, lw=1.7 if name == "both values" else 1.3, ms=3.4, mec="white", mew=0.5, zorder=4 if name == "both values" else 3, **s)
for k, t, xy, ha in (("all", "close every\nrelation", (17.5, 3.40), "left"), ("safe", "the seven listed\nrelations", (30.5, 0.92), "left"), ("nothing", "close\nnothing", (66.5, 0.52), "center")):
    x, y = 100 * float(Q[k]["outdated"]), 100 * float(Q[k]["lost"])
    ax.plot([x], [y], marker="o", ms=6.2, mfc="none", mec=fs.INK, mew=1.1, zorder=6, clip_on=False)
    ax.text(*xy, t, ha=ha, va="center", fontsize=8, linespacing=1.0)
ax.text(35, 2.45, "wait some months", ha="left", va="center", fontsize=8, color=fs.SOFT)
ax.annotate("relation by\nrelation", (15.7, 1.98), xytext=(1.2, 1.55), ha="left", va="center", fontsize=8, color=fs.SOFT, linespacing=1.0, arrowprops=dict(arrowstyle="-", color=fs.SOFT, lw=0.6, shrinkB=2))
ax.text(12.6, 0.80, "by the two\nvalues", ha="right", va="center", fontsize=8, color=fs.SLOTS[0]["color"], linespacing=1.0)
ax.set_xlim(0, 70)
ax.set_ylim(0, 3.7)
ax.set_xticks([0, 20, 40, 60])
ax.set_yticks([0, 1, 2, 3])
fs.grid(ax, "y")
ax.set_xlabel("Questions that see an outdated fact (%, lower is better)")
ax.set_ylabel("Questions whose own fact\nis hidden (%, lower is better)")
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "tradeoff"), status="final", data=[{k: r[k] for k in ("rule", "step", "outdated", "lost", "lost_lo", "lost_hi")} for r in C],
        alt="Line chart. Horizontal axis: questions with an outdated fact in view, vertical axis: questions whose own fact is hidden, both in percent. Closing nothing leaves an outdated fact in view of 66 percent of the questions and hides nothing. "
            "The seven listed relations bring this to 29 percent and hide 0.6 percent. Closing every relation brings it to 11 percent and hides 3.3 percent. The rule that looks at both values lies lowest around a fifth of outdated questions, "
            "the list just above it, and waiting some months before closing highest.")
print("ok")
