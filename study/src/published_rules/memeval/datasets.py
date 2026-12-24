"""Loaders of the two public dialogue benchmarks and a hand-made dialogue for the tests.

The dataset agent's loaders replace or extend these through `load_json` (one file of dialogues, one of questions, in
the format of schema.py). All loaders return (dialogues by id, list of questions)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import urllib.request
from dataclasses import replace
from typing import Any

from .schema import Dialogue, Evidence, Question, Session, Turn, dialogue_from_json, question_from_json

Loaded = tuple[dict[str, Dialogue], list[Question]]

SOURCES = {
    "longmemeval_s_cleaned.json": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
        "98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json", 277383467,
        "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442", "MIT"),
    "longmemeval_oracle.json": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
        "98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_oracle.json", 15388478,
        "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c", "MIT"),
    "locomo10.json": ("https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json", 2805274,
                      "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4", "CC BY-NC 4.0"),
    "locomo_errors.json": ("https://raw.githubusercontent.com/dial481/locomo-audit/main/errors.json", 150552,
                           "f298ef46263fada20688a1d672be37d4f488c6da3b19343eea55ae5c1b5fe55e", "CC BY-NC 4.0"),
}


def fetch(name: str, folder: str, log=print) -> str:
    """Download from the official source once; size and SHA-256 are printed and must agree."""
    url, size, sha, lic = SOURCES[name]
    p = os.path.join(folder, name)
    if not os.path.exists(p):
        os.makedirs(folder, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "memeval"})
        with urllib.request.urlopen(req, timeout=120) as r, open(p + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(p + ".part", p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    ok = h.hexdigest() == sha and os.path.getsize(p) == size
    log(f"{name}: {os.path.getsize(p)} bytes, sha256 {h.hexdigest()}, licence {lic}, {'as expected' if ok else 'NOT AS EXPECTED'}")
    if not ok:
        raise RuntimeError(f"{name} is not the expected file")
    return p


# ----------------------------------------------------------------------------------------------------- LongMemEval
def lme_time(s: str) -> dt.datetime:
    return dt.datetime.strptime(re.sub(r"\s*\(\w+\)\s*", " ", s), "%Y/%m/%d %H:%M")


def _labels(path: str | None) -> dict[str, Any]:
    p = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "lme_ku_versions.json")
    if not os.path.exists(p):
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "labels", "lme_ku_versions.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)["labels"]


def longmemeval(path: str | list[dict[str, Any]], labels: str | None = None, types: tuple[str, ...] | None = None, pit: bool = False,
                limit: int | None = None) -> Loaded:
    """LongMemEval questions, each with its own history. Knowledge-update questions carry version labels: the older
    statement has the role superseded and its value is listed as outdated; if the question asks for an earlier value
    the newer value is listed as later. `pit=True` gives instead the questions asked between the two statements: the
    older value is right and the newer statement has the role future (or nothing was known yet).
    `path` may be the list of records itself (the M file is read record by record)."""
    if isinstance(path, str):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = path
    lab = _labels(labels)
    D: dict[str, Dialogue] = {}
    Q: list[Question] = []
    for x in data:
        if types and x["question_type"] not in types:
            continue
        if pit and not lab.get(x["question_id"], {}).get("pit"):
            continue
        if limit is not None and len(Q) >= limit:
            break
        # 43 of the 500 questions have an evidence session dated later on the day of the question, so the release is
        # exact to the day only: a question counts as asked at the end of its day
        asked = lme_time(x["question_date"]).replace(hour=23, minute=59)
        order = sorted(range(len(x["haystack_dates"])), key=lambda i: (lme_time(x["haystack_dates"][i]), i))
        ss, ev, used = [], [], {}
        at: dict[tuple[str, int], str] = {}
        for i in order:
            sid = x["haystack_session_ids"][i]
            used[sid] = used.get(sid, 0) + 1
            u = sid if used[sid] == 1 else f"{sid}~{used[sid]}"          # 13 histories hold a session twice
            when = lme_time(x["haystack_dates"][i])
            turns = tuple(Turn(f"{u}#{j}", t["role"], t["content"]) for j, t in enumerate(x["haystack_sessions"][i]))
            ss.append(Session(u, when, turns))
            for j, t in enumerate(x["haystack_sessions"][i]):
                at[(sid, j)] = f"{u}#{j}"
                if t.get("has_answer") and when <= asked:
                    ev.append((f"{u}#{j}", sid))
        qid, did = x["question_id"], x["question_id"]
        D[did] = Dialogue(did, tuple(ss))
        ans = str(x["answer"])
        q = Question(qid, did, qid, x["question_type"], x["question"], asked, ans, answerable="_abs" not in qid,
                     evidence=tuple(Evidence(t) for t, _ in ev), judge_task=x["question_type"])
        l = lab.get(qid)
        if l and (pit or l["kind"] in ("current", "previous")):
            # The two releases (oracle, S) give the same session different dates, so order and times are read from this
            # file; the label file only names sessions, turns and values.
            start = {s.sid: s.when for s in ss}
            old, new = l["older"], l["newer"]
            e_old = [at[(old["session"], j)] for j in old["turns"]]
            e_new = [at[(new["session"], j)] for j in new["turns"]]
            a, b = start[old["session"]], start[new["session"]]
            twice = used[old["session"]] > 1 or used[new["session"]] > 1             # the M file repeats sessions
            if a >= b or twice:           # the newer value was said first, or one of the two was said again: no version labels
                if pit:
                    continue
                l = {**l, "kind": "none"}
                q = replace(q, flags=("version_order" if a >= b else "statement_repeated",))
        if l and l["kind"] == "current":
            q = replace(q, gold_aliases=tuple(new["values"]), outdated_values=tuple(old["values"]), evidence=tuple(
                [Evidence(t) for t in e_new] + [Evidence(t, "superseded") for t in e_old]))
        elif l and l["kind"] == "previous":
            q = replace(q, gold_aliases=tuple(old["values"]), future_values=tuple(new["values"]),
                        evidence=tuple(Evidence(t) for t in e_old))
        elif l and l["kind"] == "derived":
            q = replace(q, gold_aliases=tuple(l["newer"]["values"]), outdated_values=tuple(l["older"]["values"]))
        elif l and l["kind"] == "none":
            q = replace(q, gold_aliases=tuple(l["newer"]["values"]))
        if pit:
            t = a + dt.timedelta(days=1) if l["pit_when"] == "soon" and a + dt.timedelta(days=1) < b else a + (b - a) / 2
            t = t.replace(second=0, microsecond=0)
            known = l["pit"] == "value"
            q = Question(qid + "@then", did, qid, "knowledge-update", x["question"], t, l["pit_gold"],
                         tuple(old["values"]) if known else (), known,
                         tuple(Evidence(e) for e in e_old if known) + tuple(Evidence(e, "future") for e in e_new),
                         future_values=tuple(new["values"]), judge_task="knowledge-update")
        Q.append(q)
    return D, Q


# ---------------------------------------------------------------------------------------------------------- LoCoMo
LOCOMO_TYPE = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


def locomo(path: str, errors: str | None = None, categories: tuple[int, ...] = (1, 2, 3, 4, 5)) -> Loaded:
    """Ten conversations of two named people. Photo captions are part of the turn. Adversarial questions ask one
    person about a fact of the other: they are unanswerable, their evidence has the role other and their published
    wrong answer is listed as the other person's value. Every question is asked one day after the last session."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    bad: dict[str, str] = {}
    if errors:
        with open(errors, encoding="utf-8") as f:
            bad = {e["question_id"]: e["error_type"] for e in json.load(f)}
    D: dict[str, Dialogue] = {}
    Q: list[Question] = []
    for n, x in enumerate(data):
        c, did = x["conversation"], x["sample_id"]
        ks = sorted(int(k.split("_")[1]) for k in c if re.fullmatch(r"session_\d+", k) and c[k])
        ss = []
        for k in ks:
            when = dt.datetime.strptime(c[f"session_{k}_date_time"].strip().upper(), "%I:%M %p ON %d %B, %Y")
            ss.append(Session(f"S{k}", when, tuple(
                Turn(t["dia_id"], t["speaker"], t["text"] + (f" [photo: {t['blip_caption']}]" if t.get("blip_caption") else ""))
                for t in c[f"session_{k}"])))
        ss.sort(key=lambda s: s.when)
        D[did] = Dialogue(did, tuple(ss), (c["speaker_a"], c["speaker_b"]))
        tids = {t.tid for s in ss for t in s.turns}
        asked = (ss[-1].when + dt.timedelta(days=1)).replace(hour=12, minute=0)
        for i, q in enumerate(x["qa"]):
            cat = int(q["category"])
            if cat not in categories:
                continue
            ids = []
            for e in q.get("evidence", []):
                ids += [f"D{int(a)}:{int(b)}" for a, b in re.findall(r"D:?(\d+):(\d+)", str(e))]
            ids = [e for e in dict.fromkeys(ids) if e in tids]
            err = bad.get(f"locomo_{n}_qa{i}")
            flags = ("gold_error",) if err and err != "WRONG_CITATION" else ("evidence_error",) if err else ()
            adv = cat == 5
            gold = str(q.get("answer", "")) if not adv else (
                "The conversation does not say this about the person asked about; it was said about the other person "
                f"({q.get('adversarial_answer', '')}).")
            Q.append(Question(f"{did}-q{i}", did, did, LOCOMO_TYPE[cat], q["question"], asked, gold, answerable=not adv,
                              evidence=tuple(Evidence(e, "other" if adv else "current") for e in ids),
                              other_values=(str(q["adversarial_answer"]),) if adv and q.get("adversarial_answer") else (),
                              judge_task="temporal-reasoning" if cat == 2 else "general", flags=flags))
    return D, Q


def load_json(dialogues: str, questions: str) -> Loaded:
    """Data in the harness's own format (one JSON object per line), for the dataset agent's loaders."""
    D = {}
    for line in open(dialogues, encoding="utf-8"):
        d = dialogue_from_json(json.loads(line))
        D[d.did] = d
    return D, [question_from_json(json.loads(line)) for line in open(questions, encoding="utf-8")]


def from_bundle(b: dict[str, Any]) -> Loaded:
    """The dataset agent's common form (data/loaders.py) as classes of schema.py. Session-level evidence becomes the
    evidence of all turns of that session."""
    D = {d["did"]: dialogue_from_json({**d, "sessions": [{**s, "turns": [
        [t["tid"], t["speaker"], t["text"]] if isinstance(t, dict) else t for t in s["turns"]]} for s in d["sessions"]]})
        for d in b["dialogues"]}
    Q = []
    known = {f for f in Question.__dataclass_fields__}
    for q in b["questions"]:
        turns = {t.tid for s in D[q["did"]].sessions for t in s.turns}
        by_sid = {s.sid: [t.tid for t in s.turns] for s in D[q["did"]].sessions}
        ev = []
        for i, role in q.get("evidence", []):
            ev += [[i, role]] if i in turns else [[t, role] for t in by_sid.get(i, [])]
        Q.append(question_from_json({**{k: v for k, v in q.items() if k in known}, "evidence": ev,
                                     "cluster": str(q.get("cluster", q["did"])), "gold": str(q.get("gold", ""))}))
    return D, Q


def look_back(D: dict[str, Dialogue], questions: list[Question]) -> list[Question]:
    """The same questions put at the end of the whole history: "As of <date>: ...". The moment of asking becomes the end of
    the day of the last session, the old one becomes the time asked about. Right answer, values and roles stay. A question is
    left out if the later statement was made on the very day that is named, because a day cannot tell the two apart."""
    out = []
    for q in questions:
        late = set(q.ids("future"))
        if any(t.tid in late for s in D[q.did].sessions if s.when.date() <= q.asked_at.date() for t in s.turns):
            continue
        now = max(D[q.did].sessions[-1].when, q.asked_at).replace(hour=23, minute=59, second=0, microsecond=0)
        out.append(replace(q, qid=q.qid + "@back", asked_at=now, about=q.asked_at, text=f"As of {q.asked_at:%Y-%m-%d}: {q.text}"))
    return out


def pick(questions: list[Question], n: int, seed: str = "20261223") -> list[Question]:
    """n questions in a fixed pseudo-random order that does not depend on the order of the file."""
    return sorted(questions, key=lambda q: hashlib.sha256((seed + q.qid).encode()).hexdigest())[:n]


def trim(D: dict[str, Dialogue], Q: list[Question], extra: int) -> Loaded:
    """Shorter histories for tests of the slow write path: the sessions with labelled evidence and the `extra`
    sessions nearest to them in time. Results on trimmed histories are no benchmark results."""
    keep: dict[str, set[str]] = {}
    for q in Q:
        ev = {e.tid for e in q.evidence}
        ss = D[q.did].sessions
        hot = [i for i, s in enumerate(ss) if any(t.tid in ev for t in s.turns)] or [len(ss) - 1]
        near = sorted(range(len(ss)), key=lambda i: (min(abs(i - h) for h in hot), i))[:len(hot) + extra]
        keep.setdefault(q.did, set()).update(ss[i].sid for i in near)
    return {d: replace(D[d], sessions=tuple(s for s in D[d].sessions if s.sid in k)) for d, k in keep.items()}, Q
