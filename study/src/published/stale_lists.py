"""The seven memory rules of StaleBench written again (after stalebench/policies.py, thenexuslab/stalebench-release 724fccc1ec4c, Apache-2.0), to rebuild the
five memories that each rule showed for the 468 questions of the test part. Input: released statements, questions, keys (CC0) and one embedding per text.
Whether the lists are the right ones is checked afterwards: every prompt made from them has to stand in the released answer cache (runs/stale_readers.py)."""
import re

import numpy as np

TOP = 5


def norm(t):
    """Punctuation of the sentence goes, dots inside names stay; 's is cut."""
    t = t.rstrip(",;:!?)\u201d\"'").lstrip("(\u201c\"")
    for s in ("\u2019s", "'s"):
        if t.endswith(s):
            t = t[:-len(s)]
    while t.endswith(".."):
        t = t[:-1]
    if t.endswith(".") and t.count(".") == 1 and not (len(t) == 2 and t[0].isalpha()):
        t = t[:-1]
    return t


class Exact:
    """Longest name of the list that stands in the text as a mention of its own."""

    def __init__(self, subjects):
        self.by = {}
        for f in sorted(set(subjects), key=lambda x: (-len(x), x)):
            self.by.setdefault(tuple(norm(t) for t in f.split()), f)
        self.longest = max(map(len, self.by))

    def __call__(self, text):
        raw = re.findall(r"\S+", text); tok = [norm(r) for r in raw]
        for n in range(min(self.longest, len(tok)), 0, -1):
            for i in range(len(tok) - n + 1):
                f = self.by.get(tuple(tok[i:i + n]))
                if f is None or i + n < len(tok) and tok[i + n][:1].isupper():
                    continue
                if i and raw[i - 1][:1].isupper() and raw[i - 1][0].isalpha() and raw[i - 1][-1] not in ",;:.":
                    continue
                return f
        return None


class Similar:
    """Runs of capitalised words, each linked to the name with the most common groups of three letters (Jaccard), if at least tau."""

    MENTION = re.compile(r"(?:[A-Z\u00C0-\u024F][\w.\u00C0-\u024F'-]*(?:\s+(?:of|the|de|van|von))?\s*)+")

    def __init__(self, subjects, tau=0.2):
        self.tau, self.names, self.index = tau, sorted(set(subjects)), {}
        self.grams = [self.tri(c) for c in self.names]
        for i, g in enumerate(self.grams):
            for x in g:
                self.index.setdefault(x, []).append(i)

    @staticmethod
    def tri(t):
        t = f"  {t.lower()} "
        return {t[i:i + 3] for i in range(len(t) - 2)}

    def __call__(self, text):
        best, sim = None, 0.0
        for m in self.MENTION.finditer(text):
            span = m.group(0).strip(" .,;:")
            if len(span) < 3:
                continue
            q, n = self.tri(span), {}
            for g in q:
                for i in self.index.get(g, ()):
                    n[i] = n.get(i, 0) + 1
            for i in sorted(n):
                s = n[i] / (len(q) + len(self.grams[i]) - n[i])
                if s > sim or s == sim and best is not None and self.names[i] < best:
                    best, sim = self.names[i], s
        return best if best is not None and sim >= self.tau else None


def store(E, keys):
    """Slots after the whole stream: a statement whose key is known replaces the old content of its slot. keys: list, or a function of (matrix of the slots, embedding)."""
    slot, at, M = [], {}, np.zeros_like(E)
    for i in range(len(E)):
        if callable(keys):
            j = keys(M[:len(slot)], E[i]) if slot else None
        else:
            j = at.get(keys[i]) if keys[i] is not None else None
        if j is None:
            j = len(slot); slot.append(i)
            if not callable(keys) and keys[i] is not None:
                at[keys[i]] = j
        else:
            slot[j] = i
        M[j] = E[i]
    return np.array(slot)


def near(tau):
    def f(M, e):
        s = M @ e; j = int(np.argmax(s))
        return j if s[j] > tau else None
    return f


def lists(S, Q, K, E, Qe, tau=0.6, fuzzy=0.2, k=2):
    """{rule: for every question the statements (row numbers) at the first five places}"""
    names = [x["subject"] for x in K]; fact = {s: x["fact_key"] for x in K for s in x["fact_ids"]}; t = np.array([s["t"] for s in S])
    ex, si = Exact(names), Similar(names, fuzzy)
    kex, ksi = [ex(s["text"]) for s in S], [si(s["text"]) for s in S]; qsi = [si(q["question"]) for q in Q]
    every = np.arange(len(S)); own = np.array([str(x) for x in ksi])
    order = lambda rows, q: rows[np.argsort(-(E[rows] @ Qe[q]), kind="stable")]                         # noqa: E731

    def first(rows, q):                                                       # those with the key of the question first, the newest of them at the top
        o = order(rows, q)
        if qsi[q] is None:
            return o
        hit = [i for i in o if own[i] == str(qsi[q])]
        return np.array(sorted(hit, key=lambda i: -t[i]) + [i for i in o if own[i] != str(qsi[q])])

    def late(rows, q):
        o = list(order(rows, q))
        return np.array(sorted(o[:k], key=lambda i: -t[i]) + o[k:])
    rules = {"cosine-rag": (every, order), "time-rerank": (every, late), "reconsolidation": (store(E, near(tau)), order), "lexical-key": (store(E, kex), order), "fuzzy-read-key": (every, first), "fuzzy-rw-key": (store(E, ksi), first), "keep-latest-oracle": (store(E, [fact.get(s["id"]) for s in S]), order)}
    return {r: [[int(i) for i in f(rows, q)[:TOP]] for q in range(len(Q))] for r, (rows, f) in rules.items()}, {r: len(rows) for r, (rows, _) in rules.items()}
