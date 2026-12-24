"""MEM-R1: the router of the study once more on the questions that were already read, with the prompt as it was and with the day of asking in it (PLAN_MEM_R1.md). The two prompts differ in one line:
  before   Question: {question}
  after    Question (asked on {day}): {question}          the line of the pair test when asked (qtime.judge.QUESTION_TIME)
Model files, settings (llama.cpp, 8 bits, 4,096 tokens of context, all threads), score (log-odds of yes against no for the first token) and the blocks of 30 and 20 questions are those of MEM-S1, S2, S3a, S3b and S4.
Every block is asked with both prompts, so whatever comes back holds pairs. out/result.json is written after every block.
Usage: python3 router_date.py <minutes for the whole job>      in this folder, with results/reading/MEM-R1/questions.json beside it"""
import gc, hashlib, json, os, sys, time

T0, LIMIT = time.time(), float(sys.argv[1])
import lmcore                                                              # noqa: E402
from memeval.llm import LlamaCppEngine                                     # noqa: E402
from qtime.judge import KIND, kind_messages                                # noqa: E402

LINE, DATED = "Question: {ask}", "Question (asked on {asked}): {ask}"
assert KIND.count(LINE) == 1
NEW = KIND.replace(LINE, DATED)
LlamaCppEngine.speed = lambda self, **k: {}                                 # the speed test of the study (a minute and a half) is left out; it scores nothing
Q = json.load(open("questions.json", encoding="utf-8"))
BLOCK = {"S1": 30, "S4": 30, "S2": 20, "S3a": 20, "S3b": 20}
R = {"name": "MEM-R1_router_date", "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prompt before": KIND, "prompt after": NEW, "questions sha256": hashlib.sha256(open("questions.json", "rb").read()).hexdigest(),
     "code": {n: hashlib.sha256(open(n, "rb").read()).hexdigest()[:16] for n in ("router_date.py", "lmcore.py", "memeval/llm.py", "qtime/judge.py")}, "models": {}, "rows": []}
os.makedirs("out", exist_ok=True)


def left(): return LIMIT - (time.time() - T0) / 60
def before(q): return kind_messages(q["text"])[0]["content"]
def after(q): return NEW.format(ask=" ".join(q["text"].split()), asked=q["asked"])


def save(end=False):
    R["minutes"], R["complete"] = round((time.time() - T0) / 60, 2), end
    with open("out/part.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=0)
    os.replace("out/part.json", "out/result.json")


q0 = Q["qwen3-1.7b"][-1]
print("--- before\n" + before(q0) + "\n--- after\n" + after(q0) + "\n---", flush=True)
for m, v in Q.items():
    if left() < 2:
        print(m, "not started, no time", flush=True); break
    lm = lmcore.LM(m, 8, left() - .5)
    print(f"[{time.time() - T0:.0f} s] {m} loaded", flush=True)
    for run in dict.fromkeys(q["run"] for q in v):
        w = [q for q in v if q["run"] == run]
        for a in range(0, len(w), BLOCK[run]):
            b = w[a:a + BLOCK[run]]
            ok = all(lm.block([dict(id=f"{run}|{q['id']}|{p}", mode="odds", prompt=f(q)) for q in b]) for p, f in (("before", before), ("after", after)))
            if not ok:
                print("time is up", flush=True); break
            rows = [{**{k: q[k] for k in ("id", "run", "set", "kind", "cluster", "asked")}, "model": m, "stored": q["before"], "before": lm.out[f"{run}|{q['id']}|before"], "after": lm.out[f"{run}|{q['id']}|after"]} for q in b]
            R["rows"] += rows; R["models"][m] = {k: x for k, x in lm.stat().items() if k != "answers at the token limit"}; save()
            say = lambda p: {k: f"{sum(r[p] > 0 for r in rows if r['kind'] == k)} of {sum(r['kind'] == k for r in rows)}" for k in ("present", "past", "other")}      # noqa: E731
            print(f"[{time.time() - T0:.0f} s] {m} {run} {len(rows)} questions | read as present, before {say('before')} | after {say('after')} | largest difference to the stored score {max(abs(r['before'] - r['stored']) for r in rows):.3f}", flush=True)
    del lm; gc.collect()
save(len(R["rows"]) == sum(map(len, Q.values())))
print("rows", len(R["rows"]), "of", sum(map(len, Q.values())), "| minutes", R["minutes"], flush=True)
