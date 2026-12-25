"""One run of at most 55 minutes on one A100: two larger open models read all questions of the main table (PLAN_SEALED.md, amendments 1, 2 and 3). Order for each model: losses from other sets, real histories, ValidMem, Memora; the
second model starts when the first is through. Every step runs in a process and a folder of its own; its files lie in out/<model>_<step>/.
Nothing is lost if the run is cut: every batch of answers is written at once to out/<model>_<step>/cache.jsonl, a step that meets the end of the time evaluates what it has read, and every two minutes the new answers are printed in
packed form (===PARTIAL <step> <number of lines> <base64 of gzip of JSON lines>), so that they stand in the saved notebook too. Work for the processor (items, vectors of the notes) and the downloads run beside the first steps.
Usage: python3 gpu_main.py <joint sha256 of plan and amendment 1> <sha256 of amendment 3>        MEM50_MINUTES (default 55): after this time nothing goes on"""
import base64, gzip, hashlib, json, os, shutil, signal, subprocess, sys, time

PLAN, THIRD, HERE, T0 = sys.argv[1], sys.argv[2], os.getcwd(), time.time()
MODELS = os.environ.get("MEM50_MODELS", "qwen3-8b,phi-4").split(",")
TOTAL = float(os.environ.get("MEM50_MINUTES", "55"))
PRINT_FIRST = float(os.environ.get("MEM51_PRINT_FIRST", "27"))              # until this minute the first model also reads the lists with printed marks; later the time belongs to the second one
TEST = json.loads(os.environ.get("MEM50_TEST", "{}"))                      # local test and rehearsal: opened sets in the place of the two dialogue sets
STUB, CPU = bool(os.environ.get("MEMEVAL_STUB")), bool(os.environ.get("MEM50_CPU"))
REPLAY = os.environ.get("MEM51_REPLAY_DIR")                                 # a folder <model>_<step>/cache.jsonl and engine.json, made by from_partial.py: no card, no model, the stored answers are evaluated by the same programs
D = {"validmem": "validmem {m} 16 {t} 1/1 193,150,42 --plan " + PLAN, "memora": "memora {m} 16 {t} 1/1 150,150,60 --plan " + PLAN, **TEST.get("dialogues", {})}
LOG, STATUS, SEEN, ROOM = [], {}, {}, [520_000]                             # ROOM: characters that partial results may still print; the notebook keeps about 700,000
def left(): return TOTAL - (time.time() - T0) / 60
def say(*a): print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


got = hashlib.sha256(open("code/PLAN_SEALED_AMENDMENT_3.md", "rb").read()).hexdigest()
if got != THIRD: raise SystemExit(f"amendment 3 in this folder has the hash {got[:16]}, asked for was {THIRD[:16]}")
if not STUB and not CPU and not REPLAY:
    card = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip(); say("card:", card or "none")
    if "A100" not in card: raise SystemExit("this job is for an A100")


def folder(name, losses=None):
    w = os.path.join(HERE, "w_" + name); shutil.copytree(os.path.join(HERE, "code"), w)
    if losses: shutil.copy(losses, os.path.join(w, "losses.json"))
    return w


def start(name, cmd, losses=None, **env):
    w, o = folder(name, losses), os.path.join(HERE, "out", name); os.makedirs(o); os.symlink(o, os.path.join(w, "out"))
    f = open(os.path.join(o, "log.txt"), "w"); r = os.path.join(HERE, REPLAY or "-", name, "cache.jsonl")
    if REPLAY and not name.startswith("prep_"):
        if not os.path.exists(r): cmd = "echo the cut run holds no answers of this step; exit 4"
        env = {**env, "MEM51_REPLAY": r}
    env = {"MEM51_DEADLINE": str(T0 + 60 * TOTAL - (4 if STUB else 75)), **env}          # the rest is for evaluating and writing
    return name, subprocess.Popen(["bash", "-c", cmd], cwd=w, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT, start_new_session=True), os.path.join(o, "log.txt"), time.time()


def partial(name):
    """prints the answers that have come since the last look, in packed form; keys are cut to ten digits, numbers to three places"""
    p = f"out/{name}/cache.jsonl"
    if not os.path.exists(p): return
    with open(p, "rb") as f:
        f.seek(SEEN.get(name, 0)); b = f.read()
    b = b[:b.rfind(b"\n") + 1]
    if not b: return
    if name not in SEEN: print(f"===ENGINE {name} " + json.dumps(json.load(open(f"out/{name}/engine.json"))), flush=True)
    rows = []
    for x in b.decode("utf-8").splitlines():
        k, v = json.loads(x)
        try: v = round(float(v), 3)
        except ValueError: pass
        rows.append([k[:10], v])
    s = base64.b64encode(gzip.compress(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode(), 9)).decode()
    if len(s) > ROOM[0]:
        if ROOM[0] > 0: say("no room for further partial results, all of them lie in out/"); ROOM[0] = 0
        return
    ROOM[0] -= len(s); SEEN[name] = SEEN.get(name, 0) + len(b); print(f"===PARTIAL {name} {len(rows)} {s}", flush=True)


def finish(job, minutes, show=9):
    """waits for a process; ends it (with its children) when its time or the time of the whole job is over"""
    name, p, log, t = job
    end = min(t + 60 * minutes, T0 + 60 * TOTAL); told = time.time()
    while p.poll() is None and time.time() < end:
        time.sleep(0.2 if STUB else 1)
        if time.time() - told > (2 if STUB else 120): told = time.time(); say(name, "|", tail(log, 1)); partial(name)
    cut = p.poll() is None
    if cut: os.killpg(p.pid, signal.SIGKILL); p.wait()
    partial(name); STATUS[name] = {"return code": p.returncode, "seconds": round(time.time() - t, 1), "ended by the clock": cut}
    say("=====", name, STATUS[name]); print(tail(log, show), flush=True)
    return p.returncode == 0


def tail(log, n): return "\n".join(x[:420] for x in open(log, errors="replace").read().splitlines())[-n * 420:] if os.path.exists(log) else ""


def write():
    """after every step, so that a cut run has its summary too"""
    RUNS = {}
    for m in MODELS:
        for s in ("losses", "histories", *D):
            f = f"out/{m}_{s}/result.json"
            if os.path.exists(f):
                x = json.load(open(f)); RUNS[f"{m}_{s}"] = {"minutes": x["lm"]["minutes"], "file": x["lm"]["file"], "settings": x["lm"]["settings"], "answers at the limit": len(x["lm"]["answers at the token limit"]), "blocks not read": x["lm"]["blocks not read, time was up"],
                                                             "error": x.get("mean absolute error") or {k: v["mean absolute error, points"] for k, v in x.get("report", {}).items()}}
    json.dump({"name": "MEM-51_gpu_main", "plan": PLAN, "amendment 3": THIRD, "models": MODELS, "status": STATUS, "runs": RUNS, "minutes": round((time.time() - T0) / 60, 1)}, open("out/result.part", "w"), indent=1); os.replace("out/result.part", "out/result.json")
    return RUNS


os.makedirs("out", exist_ok=True)
json.dump({m: {"b": 0, "c1": 0, "c": 0, "c0": 0, "from": "not used: only the vectors are computed"} for m in MODELS}, open("no_losses.json", "w"))
NO = {"CUDA_VISIBLE_DEVICES": ""}
VEC = {s: os.path.join(HERE, f"vectors_{s}.npz") for s in D}
prep = {"items": start("prep_items", f"python3 losses_big.py items {HERE}/items.pkl", **NO)}
for s in D:
    prep[s] = start(f"prep_{s}", f"python3 run_dialogues.py {D[s].format(m=MODELS[0], t=50)}", "no_losses.json", MEM50_ONLY_VECTORS=VEC[s], **NO)
if not STUB and not REPLAY:
    get = "import sys; from huggingface_hub import snapshot_download as g; from memeval.llm import MODELS as M\nfor m in sys.argv[1:]: print(m, g(M[m]['id'], revision=M[m]['rev'], allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja']), flush=True)"
    prep["download"] = start("prep_download", f"python3 -c \"{get}\" {' '.join(MODELS)}", **NO)


def ready(what, minutes):
    """the processor's part of a step: waits until its process has ended"""
    if prep.get(what) is not None:
        ok = finish(prep[what], minutes, 3); prep[what] = None; return ok
    return True


def have(m):
    """the files of a model are on the disk (the download process prints a line for each)"""
    while not STUB and prep.get("download") and prep["download"][1].poll() is None and left() > 0:
        if any(x.startswith(m + " ") for x in open(prep["download"][2]).read().splitlines()): break
        time.sleep(1)


ready("items", 15)
for n_, m in enumerate(MODELS):
    if left() < (.1 if STUB else 4):
        say(m, "not started, no time"); break
    have(m); until = {"MEM51_PRINT_UNTIL": str(T0 + 60 * (PRINT_FIRST if n_ + 1 < len(MODELS) else TOTAL))}
    if not finish(start(f"{m}_losses", f"python3 losses_big.py {m} 16 {max(.1, min(15, left())):.2f} {HERE}/items.pkl {HERE}/losses_{m}.json"), 16) or not os.path.exists(f"losses_{m}.json"):
        say(m, "gave no losses, next model"); continue
    print(open(f"losses_{m}.json").read(), flush=True); write()
    finish(start(f"{m}_histories", f"python3 run_facts.py {m} 16 {max(.1, min(20, left())):.2f} 1/1 {TEST.get('facts', '')}", f"losses_{m}.json", **until), 22); write()
    for s in D:
        ready(s, 25)
        if left() < (.05 if STUB else 2.5): break
        finish(start(f"{m}_{s}", f"python3 run_dialogues.py {D[s].format(m=m, t=round(max(.1, min(25, left())), 2))}", f"losses_{m}.json", **until, **({"MEM50_VECTORS": VEC[s]} if os.path.exists(VEC[s]) else {})), 27); write()
for k, j in prep.items():
    if j is not None and j[1].poll() is None: os.killpg(j[1].pid, signal.SIGKILL)
RUNS = write(); say("done", json.dumps(STATUS)); print(json.dumps(RUNS, indent=1))
