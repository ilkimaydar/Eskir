"""Fig. 1: one career, three outcomes of closing the old note when a new one arrives. Everything drawn comes from writer/case/case.json.
Heads of the answers after a sketch of the audit. Usage: python3 -B figs/fig_case.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diagram as dg                                        # noqa: E402
import figstyle as fs                                       # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle   # noqa: E402

case = json.load(open(os.path.join(HERE, "..", "results_eskir", "case", "case.json"), encoding="utf-8"))
PLACE = {"Hebrew University of Jerusalem": "Jerusalem", "University of Michigan": "Michigan", "Center for Advanced Study in the Behavioral Sciences": "Stanford",
         "University of British Columbia": "Vancouver", "University of California, Berkeley": "Berkeley"}
year = lambda m: int(m[:4]) + (int(m[5:7]) - 1) / 12       # noqa: E731
T0, T1, X0, X1 = 1960.2, 1991.6, 0.66, 3.46
X = lambda t: X0 + (t - T0) / (T1 - T0) * (X1 - X0)        # noqa: E731

c = dg.Canvas("column", 2.60)
H, DY, YTOP = 0.105, 0.30, 2.10                             # height of a bar, distance of the rows, middle of the first row
SLOT, GREY = 1, "#8c8c8c"                                   # "close at once" has slot 1 in the whole paper
store = fs.SLOTS[SLOT]
over = dict(facecolor="white", edgecolor="none", pad=0.6)


def bar(x, y, w, h, true):
    c.ax.add_patch(Rectangle((x, y), w, h, facecolor=GREY, edgecolor="none", zorder=3) if true else
                   Rectangle((x, y), w, h, facecolor=fs.TINT[SLOT], edgecolor=store["color"], lw=0.7, hatch="////", zorder=3))


off = {p["older"]: p["months off"] for p in case["pairs"]}
drawn = []
for n, f in enumerate([f for f in case["facts"] if f["employer"] in PLACE]):
    y, name = YTOP - n * DY, PLACE[f["employer"]]
    b = next(b for b in case["belief"] if b["employer"] == f["employer"])
    a, e, k = year(f["from"]), min(year(f["to"]), T1), min(year(b["to"]), T1)
    c.text(X0 - 0.06, y, name, ha="right")
    if n:
        c.ax.plot([X0, X1], [y + DY / 2, y + DY / 2], color="#ececec", lw=0.6, zorder=0)
    bar(X(a), y + 0.008, X(e) - X(a), H, True)
    bar(X(a), y - 0.008 - H, X(k) - X(a), H, False)
    m, ty = off.get(f["employer"]), y - H / 2 - 0.012
    if m is not None and m < 0:
        c.text(X(1969.3), ty, f"closed {-m // 12} years early", ha="left", size=8)
    elif m:
        t = c.text(X(k) + 0.05, ty, f"closed {m // 12} years late", ha="left", size=8)
        t.set_bbox(over)
        t.set_zorder(8)
    elif name == "Vancouver":
        assert case["past question"]["asked in"][:4] == "1987"               # the third error: closed on the right day, but the second question needs the note
        c.text(X(a) - 0.03, y - 0.008, "closed on time,\nneeded later", ha="right", size=8)
    drawn.append({"employer": f["employer"], "row": name, "true_from": f["from"], "true_to": f["to"], "believed_to": b["to"], "months_off": m, "years_off": None if m is None else round(abs(m) / 12)})
# axis
ya = YTOP - 4 * DY - DY / 2
c.ax.plot([X0, X1], [ya, ya], color=fs.AXIS, lw=0.7, zorder=2)
for t in (1965, 1970, 1975, 1980, 1985, 1990):
    c.ax.plot([X(t)] * 2, [ya, ya - 0.035], color=fs.SOFT, lw=0.7)
    c.text(X(t), ya - 0.10, str(t), size=8, soft=True)
# the two questions: a dot where it is asked, a line at the time that it is about
now, past = case["now question"], case["past question"]
asked_then = next(q for q in case["questions"].values() if q["month"] == past["asked in"])["store that closes"][0]      # the only open note when question 2 is asked
top = YTOP + 0.21
yb = ya - 0.29
for asked, about, l1, l2, r1, r2 in ((now["month"], now["month"], "Asked in Nov. 1968:", "where does he work?", PLACE[now["right"][0]], PLACE[now["store that closes"][0]]),
                                     (past["asked in"], past["month"], "Asked in May 1987:", "where in March 1985?", PLACE[past["right"][0]], PLACE[asked_then])):
    x, xa = X(year(about)), X(year(asked))
    c.ax.plot([x, x], [ya, top], color=fs.INK, lw=1.0, ls=(0, (3, 2)), zorder=5)
    c.ax.plot([xa], [top], marker="o", ms=4, color=fs.INK, mec="white", mew=0.5, zorder=7)
    if xa > x:
        c.ax.add_patch(FancyArrowPatch((xa, top), (x, top), arrowstyle="-|>,head_length=3,head_width=1.6", color=fs.INK, lw=1.0, shrinkA=2, shrinkB=0, zorder=6))
    xt = min(x, X1 - 0.52)
    c.text(xt, top + 0.23, l1, size=8)
    c.text(xt, top + 0.11, l2, size=8, bold=True)
    c.text(xt, yb, r1, size=8)
    c.text(xt, yb - 0.145, r2, size=8)
# the answers below have heads of their own; the legend of the bars stands under them
c.text(0.04, yb, "right answer", ha="left", size=8)
c.text(0.04, yb - 0.145, "memory shows", ha="left", size=8)
for x, true, t in ((X0, True, "worked there"), (X0 + 1.02, False, "note open in the memory")):
    bar(x, yb - 0.36, 0.15, 0.08, true)
    c.text(x + 0.20, yb - 0.32, t, ha="left", size=8)
c.save(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "case"), data=drawn, status="final", alt="Time line from 1961 to 1991 with five employers of Daniel Kahneman. For each employer a grey bar shows when he worked there and a hatched bar how long the note stays open in a "
       "memory that closes the old employer when the next one begins. Jerusalem is closed twelve years too early, Michigan six and Stanford five years too late, Vancouver on time. A question of November 1968 about the "
       "present gets Michigan instead of Jerusalem; a question asked in May 1987 about March 1985 needs the note on Vancouver, but only Berkeley is open.")
print("ok")
