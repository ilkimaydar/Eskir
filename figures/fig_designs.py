"""Fig. 3: the designs, by what they do when a note arrives and when a question comes. A drawing, no measured data. The circles say whether the note that the
two questions of Fig. 1 need stays in view, if the test takes every new employer for a replacement and employers are not on the list; the last column says what is
hidden, because without it "show all" looks best (the audit). Usage: python3 -B figs/fig_designs.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diagram as dg                                        # noqa: E402
import figstyle as fs                                       # noqa: E402
from matplotlib.patches import Rectangle                    # noqa: E402

ROWS = [("show all", [], [], "", ("on", "on"), "none"),
        ("close at once", ["test"], [], "closed", ("off", "off"), "all"),
        ("close listed kinds", ["test", "list"], [], "closed", ("on", "on"), "listed"),
        ("mark and route", ["test"], ["router"], "mark", ("off", "on"), "all, now"),
        ("mark listed kinds\nand route", ["test", "list"], ["router"], "mark", ("on", "on"), "listed, now"),
        ("test when asked", [], ["test"], "", ("?", "?"), "if tested"),
        ("test and route", [], ["router", "test"], "", ("?", "on"), "if tested")]
W = {"test": 0.25, "list": 0.22, "router": 0.34}
KIND = {"test": 1, "list": 0, "router": 0}
c = dg.Canvas("column", 2.16)
L0, L1, Q0, Q1 = 0.98, 1.72, 1.76, 2.50
C = (2.62, 2.82)
TOP, DY, H = 1.74, 0.25, 0.17
yb = TOP - (len(ROWS) - 1) * DY - 0.13
for a, b, t in ((L0, L1, "note\narrives"), (Q0, Q1, "question\ncomes")):
    c.ax.add_patch(Rectangle((a, yb), b - a, TOP + 0.13 - yb, facecolor="#f4f4f4", edgecolor="none", zorder=0))
    c.text((a + b) / 2, TOP + 0.29, t, size=8)
c.text(2.72, TOP + 0.29, "needed\nnotes", size=8)
c.text(3.20, TOP + 0.29, "outdated\nhidden", size=8)
line = dict(color=fs.SOFT, lw=0.9, zorder=2, solid_capstyle="butt")
for n, (name, left, right, how, seen, hides) in enumerate(ROWS):
    y = TOP - n * DY
    c.text(L0 - 0.05, y, name, ha="right", size=8)
    c.text(3.20, y, hides, size=8)
    x, last = L0 + 0.05, None
    for t in left:
        c.box(x, y - H / 2, W[t], H, t, kind=KIND[t], size=8)
        if last:
            c.ax.plot([last, x], [y, y], **line)
        last = x + W[t]
        x = last + 0.06
    if how == "closed":
        e = last + 0.09
        c.ax.plot([last, e], [y, y], **line)
        c.ax.plot([e, e], [y - 0.055, y + 0.055], color=fs.INK, lw=1.8, zorder=3)
        if len(left) == 1:
            c.text(e + 0.035, y, "close", ha="left", size=8)
    xr = Q0 + 0.05
    if how == "mark":
        c.arrow((last, y), (xr, y), gap=0.0, lw=0.9)
        if len(left) == 1:
            c.text((last + L1) / 2 + 0.01, y + 0.065, "mark", size=8)
    last = None
    for t in right:
        c.box(xr, y - H / 2, W[t], H, t, kind=KIND[t], size=8)
        if last:
            c.ax.plot([last, xr], [y, y], **line)
        last = xr + W[t]
        xr = last + 0.06
    for x, s in zip(C, seen):
        if s == "?":
            c.text(x, y, "?", size=8)
        else:
            c.ax.plot([x], [y], marker="o", ms=5, color=fs.INK if s == "on" else "white", mec=fs.INK, mew=0.9, zorder=4)
c.save(os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "designs"), status="final", alt="Seven rows: showing all notes and six designs. Show all does nothing. Close at once tests when a note arrives and closes. Close listed kinds also looks up the list before it closes. Mark and route tests when a note "
       "arrives, keeps a mark and lets a router decide when a question comes. Mark listed kinds and route does the same for listed kinds only. Test when asked runs the test when the question comes; test and route adds the router. "
       "Circles show whether the note needed by the first and by the second question stays in view: both for show all, close listed kinds and mark listed kinds and route, none for close at once, only the second for mark and route.")
print("ok")
