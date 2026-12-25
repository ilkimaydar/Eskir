"""One small open model on a CPU for all jobs of the CPU plan: answers and yes/no log-odds, block by block, until the time is up; new answers are
printed every ten minutes, so that a lost machine costs little. Engine and pinned files: memeval.llm.LlamaCppEngine (llama.cpp, the maker's GGUF files)."""
from __future__ import annotations

import base64, gzip, json, os, subprocess, sys, time
from typing import Any, Sequence

STUB = bool(os.environ.get("MEMEVAL_STUB"))
WHEEL = ("https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
         "#sha256=9a27213ff2b65614f3a25d87cf1721829588ed475650e84ded16a8dedb033426")
FILES = {("qwen3-1.7b", 8): "Qwen3-1.7B-Q8_0.gguf", ("qwen3-4b", 8): "Qwen3-4B-Q8_0.gguf", ("qwen3-4b", 4): "Qwen3-4B-Q4_K_M.gguf", ("qwen3-8b", 4): "Qwen3-8B-Q4_K_M.gguf"}


def install() -> str:
    if STUB:
        return "stub"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", WHEEL], check=True)
    r = subprocess.run([sys.executable, "-c", "import llama_cpp as m; print(m.__version__, m.llama_print_system_info().decode())"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("llama.cpp does not load: " + r.stderr[-800:])
    return r.stdout.strip()


class LM:
    """minutes: no new block is started after this time, counted from the creation of the object."""

    def __init__(self, model: str, bits: int = 8, minutes: float = 90, ctx: int = 4096) -> None:
        from memeval.llm import LlamaCppEngine, StubEngine
        self.llama = install()
        if STUB:
            import hashlib
            yes = lambda m: None if "Answer yes or no." not in m[-1]["content"] else "yes" if hashlib.sha256(m[-1]["content"].encode()).digest()[0] < 150 else "no"      # noqa: E731
            whole = lambda m: m[-1]["content"].split("Memories:\n", 1)[1].split("\n\nCurrent date:", 1)[0] if "Memories:\n" in m[-1]["content"] else yes(m)      # noqa: E731
            self.e: Any = StubEngine(script=whole if os.environ["MEMEVAL_STUB"] == "all" else yes)       # "all": a reader that repeats its list, to test the scoring
        else:
            repo, rev, _ = LlamaCppEngine.GGUF[model]
            LlamaCppEngine.GGUF[model] = (repo, rev, FILES[model, bits])
            self.e = LlamaCppEngine(model, max_ctx=ctx, log=lambda s: None)
            self.e.settings["dtype"] = FILES[model, bits].rsplit("-", 1)[1][:-5]
        self.model, self.bits = model, bits
        self.t0, self.stop, self.told, self.slow = time.time(), time.time() + 60 * minutes, time.time(), 0.0
        self.out: dict[str, Any] = {}
        self.sent: set[str] = set()
        self.full: list[str] = []                                       # answers that used all their tokens, so perhaps cut
        self.speed = {} if STUB else self.e.speed(words=300, new=9)
        print(self.e.name, getattr(self.e, "settings", {}), self.speed, "|", self.llama, flush=True)

    def block(self, jobs: Sequence[dict[str, Any]]) -> bool:
        """jobs: {id, prompt, mode "chat" or "odds", max_new, after: id of a yes/no question that must be answered yes}. False: time is up, nothing was read."""
        if time.time() + 1.2 * self.slow > self.stop:
            return False
        t = time.time()
        for later in (False, True):
            now = [j for j in jobs if bool(j.get("after")) == later and j["id"] not in self.out and (not later or float(self.out.get(j["after"], -1)) > 0)]
            for mode in ("odds", "chat"):
                for m in sorted({j.get("max_new", 64) for j in now if j.get("mode", "chat") == mode}):
                    js = [j for j in now if j.get("mode", "chat") == mode and j.get("max_new", 64) == m]
                    msgs = [[{"role": "user", "content": j["prompt"]}] for j in js]
                    got = [round(float(x), 3) for x in self.e.log_odds(msgs)] if mode == "odds" else [x.rsplit("</think>", 1)[-1].strip()[:20000 if STUB else 600] for x in self.e.chat(msgs, max_new=m)]
                    if mode == "chat" and not STUB and m > 8:
                        self.full += [j["id"] for j, x in zip(js, got) if len(self.e.tok(x, add_special_tokens=False)["input_ids"]) >= m - 1]
                    self.out.update(zip((j["id"] for j in js), got))
        self.slow = max(0.9 * self.slow, time.time() - t)
        if time.time() - self.told > 600:
            self.tell()
        return True

    def tell(self) -> None:
        self.told = time.time()
        new = {k: v for k, v in self.out.items() if k not in self.sent}
        self.sent.update(new)
        print(f"[{(self.told - self.t0) / 60:5.1f} min] {len(self.out)} answers\n===PARTIAL " + base64.b64encode(gzip.compress(json.dumps(new, ensure_ascii=False).encode(), 9)).decode(), flush=True)

    def stat(self) -> dict[str, Any]:
        return {"model": self.model, "bits": self.bits, "file": self.e.name, "settings": getattr(self.e, "settings", {}), "speed": self.speed, "llama": self.llama, "minutes": round((time.time() - self.t0) / 60, 1), "answers at the token limit": sorted(self.full),
                **{k: round(v, 1) for k, v in self.e.stat.items()}}
