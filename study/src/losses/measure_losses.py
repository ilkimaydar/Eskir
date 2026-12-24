"""What an outdated and what a missing note cost a small reading model (losses b, c1, c0 and c), on questions of LongMemEval-S and BEAM about values that changed.
Every question is read with up to four lists of notes that differ in one note: the needed note, both notes, the outdated one alone, neither; questions about the
past with both notes and with the newer one alone. b = right(needed) - right(both); c1 = right(both) - right(outdated alone); c0 = right(needed) - right(neither);
c = right(both) - right(newer alone), past questions. Greedy answers, 48 tokens at most, right if the answer names the right value and not the other one.
For the manuscript this was done in three runs, because a run had a time limit (first a part, then the rest with 24 tokens, then the answers that had been cut, with
48); this program makes the same prompts with the same modules in one run. It saves every answer at once and goes on where it stopped.
Usage: python3 measure_losses.py qwen3-1.7b|qwen3-4b OUT [--minutes 240] [--items N]      (llama-cpp-python 0.3.38 and onnxruntime have to be installed)
MEMEVAL_STUB=1: a stand-in answers instead of the model, to test the path without weights."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "reading")]              # its own copies of memeval and qtime as they ran; loaders.py is shared
import loaders as L                                                      # noqa: E402
from memeval.datasets import fetch, longmemeval                          # noqa: E402
from memeval.embed import Cached, HashEmbedder, OnnxMiniLM               # noqa: E402
from memeval.llm import MODELS, LlamaCppEngine, StubEngine               # noqa: E402
from qtime import items as I, study                                      # noqa: E402

STUB = os.environ.get("MEMEVAL_STUB") == "1"
# questions about the past that are left out of c, because their old value grows with the calendar ("I have had my cat for six months")
GROWS = {"08e075c7@past", "2133c1b5@past", "7a87bd0c@past", "db467c8c@past", "e61a7584@past"}
arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d      # noqa: E731


def items(work):
    """the questions, exactly as in the runs: LongMemEval-S (present and past) and BEAM up to a million tokens"""
    path = os.environ.get("LONGMEMEVAL") or fetch("longmemeval_oracle.json" if STUB else "longmemeval_s_cleaned.json", work)
    D, Q = longmemeval(path)
    present = [q for q in Q if study.kind_of(q) == "present"]
    emb = Cached(HashEmbedder(256)) if STUB else Cached(OnnxMiniLM())
    cases, _ = study.make_cases({q.did: D[q.did] for q in present}, present, emb, k=30, depth=10, speakers=("user",), labelled_only=True)
    S = {"LongMemEval": I.order_by_hash(I.from_longmemeval(cases), lambda x: x.iid, "lme")}
    S["LongMemEval, past"] = I.about_the_past(S["LongMemEval"])
    if not STUB:
        rows = [(t.upper(), L.read_parquet(L.fetch("beam_" + t), columns=["conversation_id", "chat", "probing_questions"])) for t in ("100k", "500k", "1m")]
        S["BEAM"] = I.order_by_hash([x for t, r in rows for x in I.from_beam(L.parse_beam(r, t))], lambda x: x.iid, "beam")
    return {n: v for n, v in S.items() if v}


def losses(right):
    """{loss: [value, low, high, questions]} from {(set, question, list): right or not}; the questions are resampled 10,000 times"""
    out = {}
    for name, s, one, two in (("b, BEAM", "BEAM", "needed", "both"), ("b, LongMemEval", "LongMemEval", "needed", "both"), ("c1, BEAM", "BEAM", "both", "outdated"), ("c1, LongMemEval", "LongMemEval", "both", "outdated"),
                              ("c0, BEAM", "BEAM", "needed", "neither"), ("c0, LongMemEval", "LongMemEval", "needed", "neither"), ("c, LongMemEval, past", "LongMemEval, past", "both", "outdated")):
        ids = sorted({i for a, i, _ in right if a == s})
        d = np.array([float(right[s, i, one]) - float(right[s, i, two]) for i in ids if (s, i, one) in right and (s, i, two) in right and i not in GROWS])
        if len(d) >= 5:
            m = d[np.random.default_rng(20261224).integers(0, len(d), (10000, len(d)))].mean(1)
            out[name] = [round(float(v), 4) for v in (d.mean(), np.quantile(m, .025), np.quantile(m, .975))] + [len(d)]
    return out


def main():
    model, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "answers.jsonl")
    done = {}
    if os.path.isfile(log):
        for r in map(json.loads, open(log, encoding="utf-8")):
            done[r["set"], r["question"], r["list"]] = r["grade"]
    S = items(os.path.join(out, "work"))
    print({n: len(v) for n, v in S.items()}, "questions;", len(done), "answers are there already", flush=True)
    MODELS["qwen3-4b"] = {"id": "Qwen/Qwen3-4B", "rev": "1cfa9a7208912126459214e8b04321603b3df60c", "licence": "Apache-2.0", "params": 4.0e9, "tmpl": {"enable_thinking": False}}
    LlamaCppEngine.GGUF["qwen3-4b"] = ("Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q8_0.gguf")
    llm = StubEngine(os.path.join(out, "stub.jsonl")) if STUB else LlamaCppEngine(model, os.path.join(out, "cache.jsonl"), max_ctx=4096, log=lambda s: None)
    turn = [v[i] for i in range(max(map(len, S.values()))) for v in S.values() if i < len(v)][:arg("--items", 10 ** 9)]
    stop = time.time() + 60 * arg("--minutes", 240.0)
    with open(log, "a", encoding="utf-8") as f:
        for n, it in enumerate(turn):
            want = [c for c in (("both", "outdated") if it.source.endswith(", past") else ("needed", "both", "outdated", "neither")) if (it.source, it.iid, c) not in done]
            if not want:
                continue
            if time.time() > stop:
                print("time is up after", n, "of", len(turn), "questions")
                break
            for c, r in zip(want, llm.chat([I.prompt(it, c, "A") for c in want], max_new=48)):
                done[it.source, it.iid, c] = g = I.grade(it, r)
                f.write(json.dumps({"set": it.source, "question": it.iid, "list": c, "grade": g, "answer": r[:300]}, ensure_ascii=False) + "\n")
            f.flush()
    R = losses({k: v == "right" for k, v in done.items()})
    for k, v in R.items():
        print(f"{k:24s} {100 * v[0]:6.1f} points [{100 * v[1]:.1f}, {100 * v[2]:.1f}], {v[3]} questions")
    json.dump({"model": model, "losses": R, "speed": dict(llm.stat)}, open(os.path.join(out, "losses.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
