"""Open language models behind one call: `chat(list of message lists, max_new) -> list of texts`.

Greedy decoding, fixed seed, every output cached by the hash of model, revision, settings and messages in an
append-only JSON-lines file, so that a stopped run goes on where it was. Engines:
  HFEngine        transformers with left-padded batches of similar length (GPU, optional 4-bit; also CPU)
  VLLMEngine      vLLM in its own virtual environment, kept alive as a worker process (GPU)
  LlamaCppEngine  llama.cpp with the 8-bit weights published by the model's authors (CPU)
  StubEngine      no model: rules that read the prompt (local tests)
`schema`: a JSON schema the answer has to follow (vLLM and llama.cpp enforce it, the others ignore it).
`log_odds(messages)`: log P(yes) - log P(no) of the first answer token.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import signal
import re
import subprocess
import threading
import time
from typing import Any, Callable, Sequence

Msgs = list[dict[str, str]]

# id, revision (commit read on 2026-12-23), licence, chat-template arguments that switch "thinking" off
MODELS: dict[str, dict[str, Any]] = {
    "qwen3-4b": {"id": "Qwen/Qwen3-4B", "rev": "1cfa9a7208912126459214e8b04321603b3df60c",
                 "licence": "Apache-2.0", "params": 4.0e9, "tmpl": {"enable_thinking": False}},
    "qwen3-0.6b": {"id": "Qwen/Qwen3-0.6B", "rev": "c1899de289a04d12100db370d81485cdf75e47ca",
                   "licence": "Apache-2.0", "params": 0.75e9, "tmpl": {"enable_thinking": False}},
    "qwen3-1.7b": {"id": "Qwen/Qwen3-1.7B", "rev": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                   "licence": "Apache-2.0", "params": 2.0e9, "tmpl": {"enable_thinking": False}},
    "qwen3-8b": {"id": "Qwen/Qwen3-8B", "rev": "b968826d9c46dd6066d109eabc6255188de91218",
                 "licence": "Apache-2.0", "params": 8.2e9, "tmpl": {"enable_thinking": False}},
    "phi-4": {"id": "microsoft/phi-4", "rev": "2db69c1c3e91a05d2c64a3185acfbaf36f744e25",
              "licence": "MIT", "params": 14.7e9, "tmpl": {}},
    "olmo3-7b": {"id": "allenai/Olmo-3-7B-Instruct", "rev": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
                 "licence": "Apache-2.0", "params": 7.3e9, "tmpl": {}},
    "gpt-oss-20b": {"id": "openai/gpt-oss-20b", "rev": "6cee5e81ee83917806bbde320786a8fb61efebee",
                    "licence": "Apache-2.0", "params": 20.9e9, "tmpl": {"reasoning_effort": "low"}, "reasoning": True},
}


class Engine:
    name = "engine"
    reasoning = False                                     # True: the output has a thinking part before the answer

    def __init__(self, cache_path: str | None = None, log: Callable[[str], None] = print) -> None:
        self.log, self.path = log, cache_path
        self.mem: dict[str, str] = {}
        self.stat = {"calls": 0, "cached": 0, "tok_in": 0, "tok_out": 0, "seconds": 0.0, "cut": 0}      # cut: prompts longer than the context
        self.settings: dict[str, Any] = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        k, v = json.loads(line)
                        self.mem[k] = v
                    except (json.JSONDecodeError, ValueError):
                        continue                          # a line cut off by a crash
            log(f"{self.name}: {len(self.mem)} cached outputs read")

    def key(self, m: Msgs, max_new: int | str, schema: Any = None) -> str:
        what = [self.name, self.settings, m, max_new] + ([schema] if schema is not None else [])
        return hashlib.sha256(json.dumps(what, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]

    def chat(self, msgs: Sequence[Msgs], max_new: int = 64, schema: Any = None) -> list[str]:
        return self._through(msgs, [self.key(m, max_new, schema) for m in msgs],
                             (lambda m: self.run(m, max_new)) if schema is None else (lambda m: self.run(m, max_new, schema)))

    def log_odds(self, msgs: Sequence[Msgs]) -> list[float]:
        return [float(x) for x in self._through(msgs, [self.key(m, "log-odds") for m in msgs], self.run_log_odds)]

    def _through(self, msgs: Sequence[Msgs], keys: list[str], run: Callable[[list[Msgs]], tuple[list[Any], int, int]]) -> list[str]:
        todo: dict[str, Msgs] = {k: m for k, m in zip(keys, msgs) if k not in self.mem}
        self.stat["calls"] += len(msgs)
        self.stat["cached"] += len(msgs) - len(todo)
        if todo:
            ks = list(todo)
            for part in self.parts(ks):
                t = time.time()
                outs, ti, to = run([todo[k] for k in part])
                outs = [x if isinstance(x, str) else repr(round(x, 5)) for x in outs]
                dt = time.time() - t
                self.stat["seconds"] += dt
                self.stat["tok_in"] += ti
                self.stat["tok_out"] += to
                rows = list(zip(part, outs))
                self.mem.update(rows)
                if self.path:
                    with open(self.path, "a", encoding="utf-8") as f:
                        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                self.log(f"{self.name}: {len(part)} answers in {dt:.1f} s, {ti / max(dt, 1e-9):.0f} tokens/s read, "
                         f"{to / max(dt, 1e-9):.0f} tokens/s written")
        return [self.mem[k] for k in keys]

    chunk = 2000

    def parts(self, ks: list[str]) -> list[list[str]]:
        return [ks[a:a + self.chunk] for a in range(0, len(ks), self.chunk)]

    def run(self, msgs: list[Msgs], max_new: int, schema: Any = None) -> tuple[list[str], int, int]:
        """(answers, tokens read, tokens written)"""
        raise NotImplementedError

    def run_log_odds(self, msgs: list[Msgs]) -> tuple[list[float], int, int]:
        raise NotImplementedError

    def speed(self, words: int = 450, new: int = 33) -> dict[str, float]:
        """Tokens per second for one prompt, read and written separately; nothing is cached."""
        def ask(n: int) -> Msgs:
            t = " ".join(f"On day {i + n} the note says that box {(i * 7 + n) % 97} holds {(i * 13 + n) % 89} blue stones."
                         for i in range(words // 13))
            return [{"role": "user", "content": t + " Write a long story about these stones."}]
        self.run([ask(1)], 1)                                # warm-up: first call compiles and touches the weights
        t = time.time()
        _, ti, _ = self.run([ask(2)], 1)
        a = time.time() - t
        t = time.time()
        _, _, to = self.run([ask(3)], new)
        b = time.time() - t
        return {"read_tokens_per_s": round(ti / a, 1), "written_tokens_per_s": round((to - 1) / max(b - a, 1e-9), 1) if to > 1 else 0.0}

    def close(self) -> None:
        pass

    # ---- carrying finished work from one Colab session to the next -------------------------------------
    def export(self, seen: set[str], limit: int = 640_000) -> list[str]:
        """Cache entries not in `seen` as gzip + base64 pieces of at most about `limit` characters; `seen` grows."""
        import base64
        import gzip
        new = [(k, v) for k, v in self.mem.items() if k not in seen]
        seen.update(k for k, _ in new)
        out: list[str] = []
        while new:
            n = len(new)
            while True:
                b = base64.b64encode(gzip.compress(json.dumps([self.name, new[:n]], ensure_ascii=False).encode(), 9)).decode()
                if len(b) <= limit or n == 1:
                    break
                n = max(1, int(n * limit / len(b) * 0.95))
            out.append(b)
            new = new[n:]
        return out

    def load(self, pieces: Sequence[str]) -> int:
        """Fill the cache from exported pieces of the same model; others are ignored."""
        import base64
        import gzip
        n = 0
        for b in pieces:
            name, rows = json.loads(gzip.decompress(base64.b64decode(b)))
            if name == self.name:
                self.mem.update({k: v for k, v in rows})
                n += len(rows)
        return n


def token_ids(e: Engine, msgs: Sequence[Msgs], room: int) -> list[list[int]]:
    """Chat template of the model, then tokens. A prompt that is too long loses its beginning; such prompts are counted in
    stat["cut"], which every report has to show."""
    texts = [e.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **e.spec["tmpl"]) for m in msgs]
    ids = [list(x) for x in e.tok(texts, add_special_tokens=False)["input_ids"]]
    n = sum(len(x) > room for x in ids)
    if n:
        e.stat["cut"] += n
        e.log(f"WARNING {e.name}: {n} prompts are longer than {room} tokens and lose their beginning")
    return [x[-room:] for x in ids]


def first_tokens(tok: Any, word: str) -> list[int]:
    return sorted({tok(w, add_special_tokens=False)["input_ids"][0]
                   for w in (word, word.capitalize(), word.upper(), " " + word, " " + word.capitalize())})


# ------------------------------------------------------------------------------------------------- transformers
class HFEngine(Engine):
    def __init__(self, model: str, cache_path: str | None = None, four_bit: bool = False, batch_tokens: int = 24000,
                 max_batch: int = 32, max_ctx: int = 8192, dtype: str | None = None, log: Callable[[str], None] = print) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        spec = MODELS[model]
        self.name = f"{spec['id']}@{spec['rev'][:10]}"
        super().__init__(cache_path, log)
        self.reasoning = bool(spec.get("reasoning"))
        self.torch, self.spec, self.bt, self.mb, self.ctx = torch, spec, batch_tokens, max_batch, max_ctx
        cuda = torch.cuda.is_available()
        dt_ = getattr(torch, dtype) if dtype else torch.float32 if not cuda else torch.bfloat16 \
            if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        self.settings = {"engine": "transformers", "dtype": str(dt_).split(".")[-1], "4bit": four_bit}
        kw: dict[str, Any] = {"revision": spec["rev"], "dtype": dt_, "attn_implementation": "sdpa",
                              "trust_remote_code": False}
        if cuda:
            kw["device_map"] = {"": 0}
        if four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=dt_)
        self.tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"], trust_remote_code=False)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        t = time.time()
        self.model = AutoModelForCausalLM.from_pretrained(spec["id"], **kw).eval()
        g = self.model.generation_config                 # the shipped settings sample; we decode greedily
        g.do_sample, g.temperature, g.top_p, g.top_k = False, None, None, None
        log(f"{self.name}: loaded in {time.time() - t:.0f} s, {self.settings}")

    def ids(self, msgs: Sequence[Msgs], max_new: int) -> list[list[int]]:
        return token_ids(self, msgs, self.ctx - max_new)

    def run_log_odds(self, msgs):
        torch = self.torch
        ids = self.ids(msgs, 1)
        yes, no = (torch.tensor(first_tokens(self.tok, w), device=self.model.device) for w in ("yes", "no"))
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        out, total, a, scale = [0.0] * len(ids), 0, 0, 1.0
        while a < len(order):
            n = max(1, min(8 * self.mb, int(2 * self.bt * scale // len(ids[order[a]]))))
            part = order[a:a + n]
            enc = self.tok.pad({"input_ids": [ids[i] for i in part]}, return_tensors="pt").to(self.model.device)
            try:
                with torch.inference_mode():
                    z = self.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if n == 1:
                    raise
                scale *= 0.5
                continue
            for i, v in zip(part, (torch.logsumexp(z[:, yes], 1) - torch.logsumexp(z[:, no], 1)).tolist()):
                out[i] = v
            total += int(enc["attention_mask"].sum())
            a += n
        return out, total, len(ids)

    def run(self, msgs, max_new, schema=None):
        torch = self.torch
        ids = self.ids(msgs, max_new)
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        out, ti, to, a, scale = [""] * len(ids), 0, 0, 0, 1.0
        while a < len(order):
            L = len(ids[order[a]]) + max_new
            n = max(1, min(self.mb, int(self.bt * scale // L)))
            part = order[a:a + n]
            enc = self.tok.pad({"input_ids": [ids[i] for i in part]}, return_tensors="pt").to(self.model.device)
            try:
                with torch.inference_mode():
                    g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                            pad_token_id=self.tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if n == 1:
                    raise
                scale *= 0.5
                self.log(f"out of memory with a batch of {n}; batches are halved")
                continue
            g = g[:, enc["input_ids"].shape[1]:]
            for i, s in zip(part, self.tok.batch_decode(g, skip_special_tokens=True)):
                out[i] = s.strip()
            ti += int(enc["attention_mask"].sum())
            to += int((g != self.tok.pad_token_id).sum())
            a += n
        return out, ti, to

    chunk = 256


# ----------------------------------------------------------------------------------------------------------- vLLM
WORKER = r'''
import json, math, sys, time
a = json.loads(sys.argv[1])
from vllm import LLM, SamplingParams
llm = LLM(model=a["id"], revision=a["rev"], tokenizer_revision=a["rev"], dtype=a["dtype"], seed=0,
          max_model_len=a["ctx"], gpu_memory_utilization=a["mem"], enable_prefix_caching=True,
          trust_remote_code=False, quantization=a.get("quant"), **a.get("args", {}))
tok = llm.get_tokenizer()
print("@@READY@@", flush=True)

def odds(lp):                                            # the 20 most probable first tokens hold practically all mass
    s = {"yes": [], "no": []}
    for x in lp.values():
        w = (x.decoded_token or "").strip().lower()
        if w in s: s[w].append(x.logprob)
    low = min(x.logprob for x in lp.values())
    f = lambda v: math.log(sum(math.exp(z) for z in v)) if v else low
    return f(s["yes"]) - f(s["no"])

for line in sys.stdin:
    r = json.loads(line)
    msgs = [json.loads(x) for x in open(r["in"], encoding="utf-8")]
    text = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **a["tmpl"]) for m in msgs]
    room = a["ctx"] - r["max_new"]
    raw = [list(x) for x in tok(text, add_special_tokens=False)["input_ids"]]
    ids = [x[-room:] for x in raw]
    kw = {}
    if r.get("schema") is not None:
        from vllm.sampling_params import StructuredOutputsParams
        kw["structured_outputs"] = StructuredOutputsParams(json=r["schema"])
    if r.get("odds"):
        kw["logprobs"] = 20
    sp = SamplingParams(temperature=0.0, max_tokens=r["max_new"], **kw)
    o = llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)
    with open(r["out"], "w", encoding="utf-8") as f:
        for x, i, z in zip(o, ids, raw):
            v = odds(x.outputs[0].logprobs[0]) if r.get("odds") else x.outputs[0].text
            f.write(json.dumps([v, len(i), len(x.outputs[0].token_ids), int(len(z) > room)]) + "\n")
    print("@@DONE@@", flush=True)
'''


class VLLMEngine(Engine):
    """`python` is the interpreter of the environment that holds vLLM (see `install_vllm`, `install_vllm_tpu`).
    `args`: further arguments of vllm.LLM; `env`: further environment variables of the worker."""

    chunk = 4000

    def __init__(self, model: str, python: str, cache_path: str | None = None, max_ctx: int = 8192, mem: float = 0.88,
                 work: str = "/content/vllm_work", start_limit: int = 900, args: dict[str, Any] | None = None,
                 env: dict[str, str] | None = None, log: Callable[[str], None] = print) -> None:
        spec = MODELS[model]
        self.name = f"{spec['id']}@{spec['rev'][:10]}"
        super().__init__(cache_path, log)
        self.reasoning = bool(spec.get("reasoning"))
        os.makedirs(work, exist_ok=True)
        self.work, self.n = work, 0
        cap = subprocess.run("nvidia-smi --query-gpu=compute_cap --format=csv,noheader", shell=True, capture_output=True,
                             text=True).stdout.strip().splitlines()
        old = bool(cap) and float(cap[0]) < 8.0          # T4 (7.5) has no bfloat16; vLLM uses its Triton attention there
        dtype = "float16" if old else "auto"
        self.settings = {"engine": "vllm", "dtype": dtype, "4bit": False}
        w = os.path.join(work, "worker.py")
        with open(w, "w") as f:
            f.write(WORKER)
        self.errpath = os.path.join(work, f"worker_{model}.log")
        arg = json.dumps({"id": spec["id"], "rev": spec["rev"], "dtype": dtype, "ctx": max_ctx, "mem": mem,
                          "tmpl": spec["tmpl"], "args": args or {}})
        t = time.time()
        env = clean_env(VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", **(env or {}))       # no usage statistics are sent
        self.p = subprocess.Popen([python, w, arg], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(self.errpath, "w"), text=True, env=env, cwd=work, start_new_session=True)
        self.lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        self._wait("@@READY@@", start_limit)
        log(f"{self.name}: vLLM ready after {time.time() - t:.0f} s, {self.settings}")

    def _reader(self) -> None:
        """vLLM logs to the same stream as our markers, so a thread reads every line at once."""
        self.tail: list[str] = []
        for line in self.p.stdout:
            self.tail = self.tail[-60:] + [line]
            self.lines.put(line.strip())
        self.lines.put(None)

    def _wait(self, word: str, limit: float) -> None:
        end = time.time() + limit
        while time.time() < end:
            try:
                x = self.lines.get(timeout=5.0)
            except queue.Empty:
                continue
            if x is None:
                break
            if x == word:
                return
        tail = "".join(self.tail)[-1500:] + "\n--- stderr ---\n" + open(self.errpath).read()[-3000:]
        self.close()
        raise RuntimeError(f"vLLM worker gave no {word} within {limit:.0f} s; end of its log:\n{tail}")

    def run_log_odds(self, msgs):
        return self.run(msgs, 1, None, True)

    def run(self, msgs, max_new, schema=None, odds=False):
        self.n += 1
        a, b = (os.path.join(self.work, f"{x}_{self.n}.jsonl") for x in ("in", "out"))
        with open(a, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in msgs)
        self.p.stdin.write(json.dumps({"in": a, "out": b, "max_new": max_new, "schema": schema, "odds": odds}) + "\n")
        self.p.stdin.flush()
        self._wait("@@DONE@@", 7200)
        rows = [json.loads(x) for x in open(b, encoding="utf-8")]
        os.remove(a), os.remove(b)
        n = sum(r[3] for r in rows)
        if n:
            self.stat["cut"] += n
            self.log(f"WARNING {self.name}: {n} prompts are longer than the context and lose their beginning")
        return [r[0] if odds else r[0].strip() for r in rows], sum(r[1] for r in rows), sum(r[2] for r in rows)

    def close(self) -> None:
        if getattr(self, "p", None) and self.p.poll() is None:
            try:
                self.p.stdin.close()
            except OSError:
                pass
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                self.p.kill()
        if getattr(self, "p", None):                      # vLLM works in processes of its own; one that stays would keep the memory of the card
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def clean_env(**more: str) -> dict[str, str]:
    """Environment for the interpreter of another virtual environment: without the package folders of this process."""
    return {**{k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONUSERBASE", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER", "MPLBACKEND")}, **more}


def install_vllm(version: str = "0.35.0", env: str = "/content/vllm_env", log: Callable[[str], None] = print) -> str:
    """vLLM in its own environment, because it needs another torch than the one Colab brings. Returns the path of
    its Python; raises if the installation fails."""
    py = f"{env}/bin/python"
    if not os.path.exists(py):
        t = time.time()
        for cmd in ([os.sys.executable, "-m", "pip", "install", "-q", "uv"],
                    [os.sys.executable, "-m", "uv", "venv", "--python", os.sys.executable, env],
                    [os.sys.executable, "-m", "uv", "pip", "install", "--python", py, f"vllm=={version}"]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("failed: " + " ".join(cmd[2:]) + "\n" + (r.stderr or r.stdout)[-2000:])
        log(f"vLLM {version} installed in {time.time() - t:.0f} s")
    r = subprocess.run([py, "-c", "import vllm, torch; print(vllm.__version__, torch.__version__)"],
                       capture_output=True, text=True, env=clean_env())
    if r.returncode:
        raise RuntimeError("vLLM does not import:\n" + r.stderr[-2000:])
    log("vLLM and its torch: " + r.stdout.strip().splitlines()[-1])
    return py


def install_vllm_tpu(version: str = "0.35.0", env: str = "/content/vllm_tpu_env", log: Callable[[str], None] = print) -> str:
    """vLLM for TPU (package vllm-tpu, Apache-2.0). Its wheel exists for Python 3.12 only, so uv makes an environment with
    that version. The torch of the package is only used on the CPU, so its small CPU build is tried before the large one."""
    py = f"{env}/bin/python"
    if not os.path.exists(py):
        t = time.time()
        uv = [os.sys.executable, "-m", "uv"]
        for cmd in ([os.sys.executable, "-m", "pip", "install", "-q", "uv"], uv + ["venv", "--python", "3.12", env]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("failed: " + " ".join(cmd[2:]) + "\n" + (r.stderr or r.stdout)[-2000:])
        for more in (["--torch-backend", "cpu"], []):
            r = subprocess.run(uv + ["pip", "install", "--python", py, *more, f"vllm-tpu=={version}"], capture_output=True, text=True)
            log(f"vllm-tpu {version} {' '.join(more) or '(default torch)'}: {'installed' if r.returncode == 0 else 'failed'} after {time.time() - t:.0f} s")
            if r.returncode == 0:
                break
        else:
            raise RuntimeError("vllm-tpu does not install:\n" + (r.stderr or r.stdout)[-2500:])
    return py


# ------------------------------------------------------------------------------------------------------ llama.cpp
class LlamaCppEngine(Engine):
    """8-bit weights (Q8_0) of the model's own GGUF repository through llama-cpp-python, one prompt after another with
    all threads. Prompts are sorted, because llama.cpp keeps the common beginning of two successive prompts."""

    GGUF = {"qwen3-0.6b": ("Qwen/Qwen3-0.6B-GGUF", "23749fefcc72300e3a2ad315e1317431b06b590a", "Qwen3-0.6B-Q8_0.gguf"),
            "qwen3-1.7b": ("Qwen/Qwen3-1.7B-GGUF", "90862c4b9d2787eaed51d12237eafdfe7c5f6077", "Qwen3-1.7B-Q8_0.gguf"),
            "qwen3-4b": ("Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q8_0.gguf"),
            "qwen3-8b": ("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q8_0.gguf")}
    PACKAGE = "llama-cpp-python==0.3.38"                  # compiled by pip, about 5 minutes on 8 threads
    chunk = 32

    def __init__(self, model: str, cache_path: str | None = None, max_ctx: int = 8192, threads: int | None = None,
                 log: Callable[[str], None] = print) -> None:
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama
        from transformers import AutoTokenizer
        spec, (repo, rev, name) = MODELS[model], self.GGUF[model]
        self.name = f"{repo}@{rev[:10]}"
        super().__init__(cache_path, log)
        self.spec, self.ctx, self.settings = spec, max_ctx, {"engine": "llama.cpp", "dtype": "Q8_0", "4bit": False}
        self.tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"], trust_remote_code=False)
        n = threads or os.cpu_count() or 1
        t = time.time()
        self.llm = Llama(model_path=hf_hub_download(repo, name, revision=rev), n_ctx=max_ctx, n_batch=512, n_ubatch=512,
                         n_threads=max(1, n // 2), n_threads_batch=n, seed=0, verbose=False)
        self.grammars: dict[str, Any] = {}
        log(f"{self.name}: loaded in {time.time() - t:.0f} s, {self.settings}, {n} threads")

    def run(self, msgs, max_new, schema=None):
        ids = token_ids(self, msgs, self.ctx - max_new - 8)
        kw: dict[str, Any] = {}
        if schema is not None:
            from llama_cpp import LlamaGrammar
            k = json.dumps(schema, sort_keys=True)
            if k not in self.grammars:
                self.grammars[k] = LlamaGrammar.from_json_schema(k, verbose=False)
            kw["grammar"] = self.grammars[k]
        out, ti, to = [""] * len(ids), 0, 0
        for i in sorted(range(len(ids)), key=lambda i: ids[i]):
            r = self.llm.create_completion(prompt=ids[i], max_tokens=max_new, temperature=0.0, top_k=1, **kw)
            out[i] = r["choices"][0]["text"].strip()
            ti += len(ids[i])
            to += int(r["usage"]["completion_tokens"])
        return out, ti, to

    def run_log_odds(self, msgs):
        import numpy as np
        ids = token_ids(self, msgs, self.ctx - 8)
        yes, no = first_tokens(self.tok, "yes"), first_tokens(self.tok, "no")
        out, ti = [0.0] * len(ids), 0
        for i in sorted(range(len(ids)), key=lambda i: ids[i]):
            z: list[float] = []

            def look(_, scores):                          # called with the logits of the first answer token
                z.append(float(np.logaddexp.reduce(scores[yes]) - np.logaddexp.reduce(scores[no])))
                return scores
            from llama_cpp import LogitsProcessorList
            self.llm.create_completion(prompt=ids[i], max_tokens=1, temperature=0.0, top_k=1,
                                       logits_processor=LogitsProcessorList([look]))
            out[i] = z[0]
            ti += len(ids[i])
        return out, ti, len(ids)


# ----------------------------------------------------------------------------------------------------- stub model
class StubEngine(Engine):
    """Reads the prompts with rules. It answers from the LAST memory line that shares most words with the question,
    says "I don't know." without one, and judges by containment. Only for tests of the pipeline."""

    name = "stub"

    def __init__(self, cache_path: str | None = None, script: Callable[[Msgs], str | None] | None = None,
                 log: Callable[[str], None] = lambda s: None) -> None:
        super().__init__(cache_path, log)
        self.script = script

    def run(self, msgs, max_new, schema=None):
        out = [self._one(m) for m in msgs]
        return out, sum(len(x["content"].split()) for m in msgs for x in m), sum(len(o.split()) for o in out)

    def run_log_odds(self, msgs):
        out = [4.0 if self._one(m).lower().startswith("yes") else -4.0 for m in msgs]
        return out, sum(len(x["content"].split()) for m in msgs for x in m), len(out)

    def _one(self, m: Msgs) -> str:
        from .text import words
        if self.script:
            s = self.script(m)
            if s is not None:
                return s
        u = m[-1]["content"]
        if "Answer yes or no only" in u:
            from .scoring import contains
            g = re.search(r"(?:Correct Answer|Rubric|Explanation): (.*?)\n\nModel Response: (.*?)\n\n", u, re.S)
            return "yes" if g and (contains(g[2], g[1]) or ("Explanation:" in u and "don't know" in g[2])) else "no"
        if "Memories:\n" in u:
            q = re.search(r"\nQuestion: (.*)\n", u)[1]
            body = u.split("Memories:\n", 1)[1].split("\n\nCurrent date:", 1)[0]
            qs = set(words(q))
            best, sc = "", 0
            for line in body.splitlines():
                n = len(qs & set(words(line.split("] ", 1)[-1])))
                if n and n >= sc:
                    best, sc = line.split("] ", 1)[-1], n
            return best or "I don't know."
        if "Relevant Date Range" in u:
            return "N/A"
        if "Session (every line starts with its turn number):" in u:      # extraction: one plain fact per user turn
            out = []
            for i, who, x in re.findall(r"^\[(\d+)\] ([^:\n]+): (.*)$", u.split("turn number):\n", 1)[1].split("\n\nWrite a JSON list", 1)[0], re.M):
                if who != "assistant":
                    w = words(x)
                    v = re.findall(r"\d[\d:,.]*|(?<!^)(?<![.!?] )[A-Z][a-z]+", x)
                    out.append({"subject": who, "attribute": " ".join(w[:2]), "value": v[0] if v else x[:30], "fact": x[:300], "turn": int(i)})
            return json.dumps(out[:8])
        if "<FACT INVALIDATION CANDIDATES>" in u:
            return '{"duplicate_facts": [], "contradicted_facts": []}'
        if "You are a smart memory manager" in u:
            import ast
            new = ast.literal_eval(u.split("```")[-2].strip())
            return json.dumps({"memory": [{"id": str(1000 + i), "text": x, "event": "ADD"} for i, x in enumerate(new)]})
        if u.startswith("Do these two facts contradict"):
            return "NO"
        if u.startswith("Estimate how long"):
            return "MONTHS"
        if "CURRENT_STATE or HISTORICAL" in u:
            return "CURRENT_STATE"
        if "Do the two notes state different values of the attribute" in u:  # yes if both share words with the question
            qs = set(words(u.split("\n", 1)[0]))
            return "yes" if all(len(qs & set(words(x.split("): ", 1)[1]))) > 1 for x in u.splitlines()[1:3]) else "no"
        if "Which notes are outdated for this question?" in u:             # all but the last of the notes that share words with it
            qs = set(words(re.search(r"\nQuestion [^:]*: (.*)\n", u)[1]))
            hit = [n for n, x in re.findall(r"^(\d+)\. \[[^\]]*\] (.*)$", u, re.M) if len(qs & set(words(x))) > 1]
            return ", ".join(hit[:-1]) or "none"
        if "FRESHNESS marker" in u:
            m = re.search(r"Messages:\n(\d+)\. (.*)", u)
            return json.dumps({"candidates": [{"serial": int(m[1]), "fact_text": m[2][:200], "answer_entity": ""}] if m else []})
        return "[]"
