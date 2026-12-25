"""MEM-52: does Qwen3-8B follow the dates or the places of the notes? Part K of N of the 300 questions of MEM-51 (career histories, half B), Q4_K_M with llama.cpp on processors, greedy, no thinking.
Every question is read with the same notes sorted by date (the prompt of MEM-51), in random order with a prompt that says so, and sorted without dates; newest first only if all of these are read and time is left.
Whole groups of three questions in the fixed order count; the clock ends the run. Usage: python3 order_read.py K/N MINUTES"""
import hashlib, json, os, resource, sys, time
import numpy as np
import facts_read as X
import order_lists as O
import order_eval as E
import lmcore

K, N = map(int, sys.argv[1].split("/"))
MINUTES, T0 = float(sys.argv[2]), time.time()
say = lambda *a: print(*a, flush=True)                      # noqa: E731
raw = open("questions.json", "rb").read()
ALL, OLD = json.loads(raw), json.load(open("answers_mem51.json", encoding="utf-8"))
say("questions of MEM-51", len(ALL), "sha256", hashlib.sha256(raw).hexdigest(), "| made there from the official files of TempReason (CC BY-SA 3.0), revision 1646dea364ac")
say("programs", {f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for f in ("order_read.py", "order_lists.py", "order_eval.py", "facts_read.py", "lmcore.py")})
MINE = {k: [x for x in ALL if x["kind"] == k][K - 1::N] for k in ("present", "past")}
GROUPS = O.turn(MINE["present"] + MINE["past"])
say("part", K, "of", N, {k: len(v) for k, v in MINE.items()}, "| groups", len(GROUPS))
for f in O.FORMS:
    say(f"--- example, {f}\n" + O.prompt(GROUPS[0][0], f))
for k, v in MINE.items():
    say("a reader of the last line would be right for", {f: round(100 * float(np.mean([O.last_value(x, f) in x["valid"] for x in v])), 1) for f in O.FORMS}, "percent of the questions about the", k)
lm = lmcore.LM("qwen3-8b", 4, MINUTES, ctx=2048)
if not lmcore.STUB:
    from huggingface_hub import hf_hub_download
    from memeval.llm import LlamaCppEngine
    repo, rev, name = LlamaCppEngine.GGUF["qwen3-8b"]
    p = os.path.realpath(hf_hub_download(repo, name, revision=rev))
    say("model file", repo, rev, name, os.path.getsize(p), "bytes, name of the stored file (SHA-256 by the hub)", os.path.basename(p))
job = lambda x, f: dict(id=f"{x['id']}|{f}", prompt=O.prompt(x, f), max_new=64)      # noqa: E731
done, over = 0, False
for g in GROUPS:
    if not lm.block([job(x, f) for x in g for f in O.MAIN]):
        over = True
        break
    done += 1
    if done % 5 == 0:
        say(f"[{(time.time() - T0) / 60:.1f} min] groups read {done} of {len(GROUPS)}")
if not over:
    for g in GROUPS:
        if not lm.block([job(x, "newest first") for x in g]):
            break
lm.tell()
os.makedirs("out", exist_ok=True)
json.dump(lm.out, open("out/answers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
res, rows = E.evaluate([x for g in GROUPS for x in g], lm.out)
same = [(X.grade(x, OLD[x["id"]]) in ("right", "both"), X.grade(x, lm.out[f"{x['id']}|sorted"]) in ("right", "both"), OLD[x["id"]] == lm.out[f"{x['id']}|sorted"]) for g in GROUPS for x in g if f"{x['id']}|sorted" in lm.out]
res["against the answers of MEM-51 at 16 bits, sorted"] = {"questions": len(same), "same verdict": sum(a == b for a, b, _ in same), "same words": sum(c for *_, c in same), "right there": sum(a for a, *_ in same), "right here": sum(b for _, b, _ in same)}
res["part"], res["groups read"], res["lm"], res["peak memory GB"] = [K, N], done, lm.stat(), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)
json.dump(res, open("out/result.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
say(json.dumps(res, indent=1))
