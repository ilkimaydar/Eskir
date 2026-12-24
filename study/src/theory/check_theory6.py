"""Counts every statement of the supplement, question by question on random small cases, in exact fractions where possible.
Usage: python3 -B check_theory6.py  -> check_theory6.json. Items 8 to 10 were added after the proof check (06:01Z)."""
import json, random
from fractions import Fraction as F
from itertools import combinations
rng = random.Random(20261224); OUT = {}
fr = lambda n=12: F(rng.randint(0, n), n)
def mean(v): return sum(v, F(0)) / len(v) if v else F(0)
def cov(x, y): return mean([a * b for a, b in zip(x, y)]) - mean(x) * mean(y)

# 1. Account: right or wrong of every question in every state, any marks. States of a now question: clean, both, no current note.
bad = noident = 0; example = None
for _ in range(20000):
    n, m, l = rng.randint(1, 5), rng.randint(0, 5), rng.randint(0, 5)
    R = lambda: F(rng.randint(0, 1))
    now = [(R(), R(), R(), rng.choice("cbx")) for _ in range(n)]                 # right if clean, if both are shown, if the current note is gone; state that the design makes
    past = [(R(), R(), rng.choice("sh")) for _ in range(m)]; oth = [(R(), R(), rng.choice("sh")) for _ in range(l)]
    lam, pi = F(l, n + m), F(m, n + m)
    true = (sum((a if s == "c" else b if s == "b" else x) - b for a, b, x, s in now) + sum((a if s == "s" else x) - a for a, x, s in past) + sum((a if s == "s" else x) - a for a, x, s in oth)) / (n + m)
    bi, ci1, hi, gi = [a - b for a, b, x, s in now], [b - x for a, b, x, s in now], [F(s == "c") for *_, s in now], [F(s == "x") for *_, s in now]
    cp, kp, co, ko = [a - x for a, x, s in past], [F(s == "h") for *_, s in past], [a - x for a, x, s in oth], [F(s == "h") for *_, s in oth]
    acc = (1 - pi) * (mean(bi) * mean(hi) - mean(ci1) * mean(gi)) - pi * mean(cp) * mean(kp) - lam * mean(co) * mean(ko)
    rest = (1 - pi) * (cov(bi, hi) - cov(ci1, gi)) - (pi * cov(cp, kp) if past else 0) - (lam * cov(co, ko) if oth else 0)
    bad += true != acc + rest; noident += true != acc
OUT["1 account plus the four covariances equals the counted change"] = {"cases": 20000, "deviations": bad, "account alone differs (losses and rates from the same questions)": noident}

# 2. Kinds with a test that misses pairs: (a) closing, (b) question, (c) question and end; b, c, c2 = loss of a present question whose older fact still holds
bad = [0] * 5; cases = 20000
for _ in range(cases):
    b, c, c2, t, s, pi = fr(), fr(), fr(), fr(), fr(), fr()
    hide = lambda w_end, w_hold, w_past: t * ((1 - pi) * ((1 - s) * b * w_end - s * c2 * w_hold) - pi * c * w_past)       # share of found pairs hidden in the three groups
    close, best_kind = hide(1, 1, 1), max(F(0), hide(1, 1, 1))
    q_best = max(hide(x, x, y) for x in (0, 1) for y in (0, 1)); full = max(hide(x, z, y) for x in (0, 1) for y in (0, 1) for z in (0, 1))
    u = (1 - s) * b - s * c2
    bad[0] += (close > 0) != (t > 0 and pi * c + (1 - pi) * s * c2 < (1 - pi) * (1 - s) * b)
    bad[1] += q_best - best_kind != t * min(pi * c, (1 - pi) * max(F(0), u))
    bad[2] += full - best_kind != t * min(pi * c + (1 - pi) * s * c2, (1 - pi) * (1 - s) * b)
    if c2 == c and b + c > 0 and t > 0:
        q = pi + (1 - pi) * s; bad[3] += (close > 0) != (q < b / (b + c))
    if c2 <= c and b + c2 > 0 and b + c > 0: bad[4] += b / (b + c) > b / (b + c2)
OUT["2 kinds: closing pays iff; the question adds; the end adds; one loss c gives q < b/(b+c); c for c' is careful"] = {"cases": cases, "deviations": bad}

# 3. The rule in words: pairs with a stated end are marked, the others by their own share
bad = badold = 0
for _ in range(20000):
    b, c = F(rng.randint(1, 12), 12), F(rng.randint(1, 12), 12); n = rng.randint(1, 8)
    pairs = [(e := rng.random() < .4, (not e) and rng.random() < .4) for _ in range(n)]           # (end stated, older fact still holds)
    g = lambda sel: sum((b if not h else -c) for p, (e, h) in zip(sel, pairs) if p)
    free = [h for e, h in pairs if not e]; s1 = F(sum(free), len(free)) if free else F(0); s0 = F(sum(h for _, h in pairs), n)
    best = max(g([(x if e else y) for e, _ in pairs]) for x in (0, 1) for y in (0, 1))
    bad += g([e or s1 < b / (b + c) for e, _ in pairs]) != best; badold += g([e or s0 < b / (b + c) for e, _ in pairs]) != best
OUT["3 rule with the share among pairs without a stated end is the best rule that sees kind and end"] = {"cases": 20000, "deviations": bad, "deviations if every pair is counted (version 5)": badold}

# 4. Router: late rule never worse than closing from the border on, whatever share r3 of the other questions is misread; the stated gain needs r3 = r1
bad = [0, 0]; k = 0
while k < 20000:
    b, c, c0, r1, r2, r3, pi, lam = fr(), fr(), fr(), F(rng.randint(0, 11), 12), fr(), fr(), fr(), F(rng.randint(0, 6), 2); T = [(F(0), F(0))] + [(fr(), fr()) for _ in range(3)]
    k += 1; R = lambda y: max(t * y - lam * c0 * f for t, f in T)
    early = max(t * ((1 - pi) * b - pi * c) - lam * c0 * f for t, f in T)
    late = lambda r: max(t * ((1 - pi) * (1 - r1) * b - pi * r2 * c) - lam * c0 * f * (1 - r) for t, f in T)
    bad[0] += late(r1) != (1 - r1) * R((1 - pi) * b - pi * c * r2 / (1 - r1))
    if pi * (1 - r2) * c >= (1 - pi) * r1 * b: bad[1] += late(r3) < early
OUT["4 router: stated gain (r3 = r1); never worse than closing from the border on (any r3)"] = {"cases": k, "deviations": bad}

# 5. Share on the day of the change bounds the need (statement and proof of the data step)
bad = 0; n5 = 20000; tight = 0
for _ in range(n5):
    W = Rr = L = Fr = 0
    for _ in range(rng.randint(1, 3)):
        n = rng.randint(1, 6); bg = sorted(rng.sample(range(40), n)); en = [x + rng.randint(1, 25) for x in bg]; q = [rng.randint(x, e - 1) for x, e in zip(bg, en)]
        for i in range(n):
            if i + 1 < n: W += en[i] > bg[i + 1]; Rr += en[i] <= bg[i + 1]
            begun = [j for j in range(n) if bg[j] <= q[i]]; last = begun[-1]
            L += last != i; Fr += any(en[j] <= q[i] for j in begun) and en[last] > q[i]
    ok = L <= W and Fr >= Rr and (L + Fr == 0 or W + Rr == 0 or F(L, L + Fr) <= F(W, W + Rr)); bad += not ok; tight += L + Fr > 0 and W + Rr > 0 and F(L, L + Fr) == F(W, W + Rr)
OUT["5 need of the questions is at most the share on the day"] = {"cases": n5, "deviations": bad, "equal": tight}

# 6. Choice by predicted gains loses at most twice the largest error of a prediction
bad = 0; worst = F(0)
for _ in range(20000):
    G = [F(0)] + [fr() - F(1, 2) for _ in range(rng.randint(1, 6))]; P = [F(0)] + [g + fr(24) - F(1, 2) for g in G[1:]]
    eps = max(abs(a - b) for a, b in zip(G, P)); reg = max(G) - G[max(range(len(P)), key=lambda i: P[i])]; bad += reg > 2 * eps; worst = max(worst, reg / eps if eps else F(0))
OUT["6 loss of the choice is at most twice the largest error"] = {"cases": 20000, "deviations": bad, "largest ratio seen": float(worst)}

# 7. Limit: every order of the scores with ties, all questions exchangeable, classes seen when the question arrives
bad = badc = tot = totc = 0
for _ in range(1500):
    n = rng.randint(1, 7); al = F(rng.randint(1, 11), 12); m = int(al * (n + 1)); Z = [(rng.randint(0, 4), rng.randint(0, 1)) for _ in range(n + 1)]
    lost = 0
    for new in range(n + 1):
        cal = sorted((z for i, (z, _) in enumerate(Z) if i != new), reverse=True); lost += m > 0 and Z[new][0] > cal[m - 1] if m <= n else 0
    tot += 1; bad += F(lost, n + 1) > al
    for cl in (0, 1):                                                      # inside a class: the calibration questions of this class only
        I = [i for i in range(n + 1) if Z[i][1] == cl]
        if len(I) < 1: continue
        mm = int(al * len(I)); x = 0
        for new in I:
            cal = sorted((Z[i][0] for i in I if i != new), reverse=True); x += mm > 0 and (Z[new][0] > cal[mm - 1] if mm <= len(cal) else True)
        totc += 1; badc += F(x, len(I)) > al
OUT["7 limit, all orders; inside classes"] = {"cases": [tot, totc], "deviations": [bad, badc]}
# 8. Section 2 as repaired: present questions of two sorts (older fact over, older fact still holds and is needed), five states, among them lists that are cleaned in part
bad = badp3 = 0
for _ in range(20000):
    n, m, l = rng.randint(1, 6), rng.randint(0, 5), rng.randint(0, 5); R = lambda: F(rng.randint(0, 1))
    now = [(R(), R(), R(), R(), h := rng.random() < .3, rng.choice("bx" if h else "cbxp")) for _ in range(n)]      # right if clean, unchanged, a needed note gone, cleaned in part; older fact still holds (nothing to clean then); state
    past = [(R(), R(), rng.choice("sh")) for _ in range(m)]; oth = [(R(), R(), rng.choice("sh")) for _ in range(l)]; lam, pi = F(l, n + m), F(m, n + m)
    true = (sum({"c": a, "b": b, "x": x, "p": p}[s] - b for a, b, x, p, h, s in now) + sum(x - a for a, x, s in past if s == "h") + sum(x - a for a, x, s in oth if s == "h")) / (n + m)
    bi, hi = [F(0) if h else a - b for a, b, x, p, h, s in now], [F(s == "c") for *_, s in now]; ci, gi = [b - x for a, b, x, p, h, s in now], [F(s == "x") for *_, s in now]
    cp, kp, co, ko = [a - x for a, x, s in past], [F(s == "h") for *_, s in past], [a - x for a, x, s in oth], [F(s == "h") for *_, s in oth]
    acc = (1 - pi) * (mean(bi) * mean(hi) - mean(ci) * mean(gi)) - pi * mean(cp) * mean(kp) - lam * mean(co) * mean(ko)
    rest = (1 - pi) * (cov(bi, hi) - cov(ci, gi)) - (pi * cov(cp, kp) if past else 0) - (lam * cov(co, ko) if oth else 0); part = (1 - pi) * mean([p - b if s == "p" else F(0) for a, b, x, p, h, s in now])
    bad += true != acc + rest + part
    # first issue of version 6: these questions in p3 with the past ones, pi still the share of past questions
    a1 = [q for q in now if not q[4]]; a2 = [q for q in now if q[4]]; grp = [(b - x, F(s == "x")) for a, b, x, p, h, s in a2] + list(zip(cp, kp))
    old = (1 - pi) * (mean([a - b for a, b, *_ in a1]) * mean([F(q[5] == "c") for q in a1]) - mean([b - x for a, b, x, *_ in a1]) * mean([F(q[5] == "x") for q in a1])) - pi * mean([g for g, _ in grp]) * mean([k for _, k in grp]) - lam * mean(co) * mean(ko)
    old += (1 - pi) * ((cov([a - b for a, b, *_ in a1], [F(q[5] == "c") for q in a1]) - cov([b - x for a, b, x, *_ in a1], [F(q[5] == "x") for q in a1])) if a1 else 0) - (pi * cov([g for g, _ in grp], [k for _, k in grp]) if grp else 0) - (lam * cov(co, ko) if oth else 0)
    badp3 += true != old + part
OUT["8 account with p2 for every present question that loses what it needs, covariances, lists cleaned in part"] = {"cases": 20000, "deviations": bad, "deviations if a present question whose older fact holds counts in p3 (first issue of version 6)": badp3}

# 9. The same account gives Statement 4 (a): p1 = t (1 - s), p2 = t s with loss c', p3 = t, p4 = f
bad = 0
for _ in range(20000):
    b, c, c2, c0, t, f, s, pi, lam = fr(), fr(), fr(), fr(), fr(), fr(), fr(), fr(), F(rng.randint(0, 6), 2)
    bad += (1 - pi) * (b * t * (1 - s) - c2 * t * s) - pi * c * t - lam * c0 * f != t * ((1 - pi) * ((1 - s) * b - s * c2) - pi * c) - lam * c0 * f
OUT["9 the account with these rates is Statement 4 (a)"] = {"cases": 20000, "deviations": bad}

# 10. Marks on a reported end, pair by pair: the border needs u of the pairs without a stated end, not u of the kind as a whole
bad = badall = k = 0
while k < 20000:
    b, c2 = F(rng.randint(1, 12), 12), F(rng.randint(1, 12), 12); n1, n2 = rng.randint(1, 6), rng.randint(1, 8); hold = rng.randint(0, n2); t2, f2 = F(rng.randint(1, 12), 12), fr()      # n1 pairs state the end; of the n2 others `hold` go on
    e, s1, s0 = F(n1, n1 + n2), F(hold, n2), F(hold, n1 + n2); u1, u0 = (1 - s1) * b - s1 * c2, (1 - s0) * b - s0 * c2
    if u1 >= 0: continue
    k += 1; gain = (n1 * t2 * b + f2 * ((n2 - hold) * b - hold * c2)) / (n1 + n2); bad += (gain > 0) != (f2 / t2 < e * b / ((1 - e) * -u1))
    if u0 < 0: badall += (gain > 0) != (f2 / t2 < e * b / ((1 - e) * -u0))
OUT["10 border for marks on a reported end, u of the pairs without a stated end"] = {"cases": k, "deviations": bad, "deviations if u is that of the whole kind": badall}
# two questions that show why the account is no identity
b_i, h_i = [F(0), F(1)], [F(1), F(0)]
OUT["example: the reader is misled in one of two questions, the test finds the other pair"] = {"b": 0.5, "p1": 0.5, "account": float(mean(b_i) * mean(h_i)), "counted": float(mean([x * y for x, y in zip(b_i, h_i)]))}
# numbers of the text
b, c = F(11, 61), F(9, 17); OUT["gpt-4o threshold and peak"] = [round(float(b / (b + c)), 4), round(float(b * c / (b + c)), 4)]
json.dump(OUT, open("check_theory6.json", "w"), indent=1); print(json.dumps(OUT, indent=1))
