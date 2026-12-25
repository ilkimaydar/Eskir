"""The interface of lmcore.py for a GPU, version of amendment 3. As in amendment 2, point 3a: the programs hand over their prompts question by question, here they wait in a queue and go to the card in large
batches as soon as one answer is looked at. New: (1) the queue is worked off in groups of whole blocks, and no new group begins after the end of the time, so a step that runs out of time keeps every whole question that it has
read; (2) every batch is written at once to out/cache.jsonl (key of the prompt, answer), so a step or a machine that is lost costs only its last batch; (3) MEM51_REPLAY=<cache file>: no model, the answers come from such a
file, and a block with a missing answer counts as not read, so a cut run can be evaluated by the same programs.
Engine and pinned weights: memeval.llm.HFEngine (transformers, 16 bits, greedy). MEM50_ONLY_VECTORS=<file>: no model; the vectors of the notes are written to the file, and the program ends."""
from __future__ import annotations

import json, os, sys, time
from typing import Any, Sequence

STUB, REPLAY = bool(os.environ.get("MEMEVAL_STUB")), os.environ.get("MEM51_REPLAY")
GROUP, SLOW = ({"odds": 60, "chat": 20}, float(os.environ.get("MEM51_SLOW", "0"))) if STUB else ({"odds": 768, "chat": 256}, 0.0)                                         # prompts between two looks at the clock


class Missing(Exception):
    """a replayed file does not hold this answer"""


def install() -> str:
    if STUB or REPLAY:
        return "stub" if STUB else "replay"
    import torch, transformers
    if not torch.cuda.is_available():
        if os.environ.get("MEM50_CPU"):                                    # rehearsal of this file with a tiny model on a processor
            return f"transformers {transformers.__version__}, torch {torch.__version__}, no card, rehearsal"
        raise SystemExit("no GPU on this machine: this job is for a card, the CPU runs have their own")
    p = torch.cuda.get_device_properties(0)
    return f"transformers {transformers.__version__}, torch {torch.__version__}, {p.name}, {p.total_memory / 2**30:.0f} GB"


def room(model: str) -> dict[str, int]:
    """batch sizes for a model on this card: tokens of one batch and prompts of one batch (the engine halves them if the card is full); small ones for a rehearsal on a processor"""
    import torch
    from memeval.llm import MODELS
    if not torch.cuda.is_available():
        return {"batch_tokens": 4000, "max_batch": 8}
    card = torch.cuda.get_device_properties(0).total_memory / 2**30; free = card - 2 * MODELS[model]["params"] / 2**30
    if free < 5:
        raise SystemExit(f"{model} does not fit on a card of {card:.0f} GB")
    return {"batch_tokens": 60000 if free > 20 else 24000 if free > 8 else 12000, "max_batch": 64 if free > 20 else 32}


def engine(model: str, ctx: int) -> Any:
    from memeval.llm import Engine, HFEngine, StubEngine
    if REPLAY:
        class Replay(Engine):
            def __init__(self) -> None:
                x = json.load(open(os.path.join(os.path.dirname(REPLAY), "engine.json"), encoding="utf-8")); self.name = x["name"]
                super().__init__(REPLAY, lambda s: print(s, flush=True)); self.settings = x["settings"]

            def _through(self, msgs, keys, run):
                got = [self.mem.get(k, self.mem.get(k[:10])) for k in keys]                  # printed partial results hold the first ten digits of a key
                if None in got: raise Missing
                self.stat["calls"] += len(keys); return got

            def speed(self, words=0, new=0): return {}
        return Replay()
    if STUB:
        import hashlib
        yes = lambda m: None if "Answer yes or no." not in m[-1]["content"] else "yes" if hashlib.sha256(m[-1]["content"].encode()).digest()[0] < 150 else "no"      # noqa: E731
        whole = lambda m: m[-1]["content"].split("Memories:\n", 1)[1].split("\n\nCurrent date:", 1)[0] if "Memories:\n" in m[-1]["content"] else yes(m)      # noqa: E731
        return StubEngine(cache_path="out/cache.jsonl", script=whole if os.environ["MEMEVAL_STUB"] == "all" else yes)       # "all": a reader that repeats its list, to test the scoring
    size = room(model); e = HFEngine(model, cache_path="out/cache.jsonl", max_ctx=ctx, log=lambda s: print(s, flush=True), **size); e.settings.update(size)
    return e


class Answers(dict):
    """answers by id; looking for one that is not there yet, or at all of them, empties the queue first"""

    def __init__(self, lm: "LM") -> None:
        super().__init__(); self.lm = lm

    def _now(self) -> None: self.lm.flush()
    def __contains__(self, k): return dict.__contains__(self, k) or bool(self.lm.queue) and (self._now() or dict.__contains__(self, k))
    def __getitem__(self, k): return dict.__getitem__(self, k) if k in self else dict.__getitem__(self, k)
    def get(self, k, d=None): return dict.__getitem__(self, k) if k in self else d
    def __len__(self): self._now(); return dict.__len__(self)
    def __iter__(self): self._now(); return dict.__iter__(self)
    def keys(self): self._now(); return dict.keys(self)
    def values(self): self._now(); return dict.values(self)
    def items(self): self._now(); return dict.items(self)


class LM:
    """minutes: nothing is taken or begun after this time, counted from the creation of the object, and never after MEM51_DEADLINE (seconds since 1970), which leaves the programs time to evaluate and to write."""

    def __init__(self, model: str, bits: int = 16, minutes: float = 90, ctx: int = 4096) -> None:
        only = os.environ.get("MEM50_ONLY_VECTORS")
        if only:
            import hashlib
            import numpy as np
            emb = sys.modules["__main__"].emb
            keys = [hashlib.sha1((k + "|" + t).encode()).hexdigest() for (k, t) in emb.row]; rows = list(emb.row.values())
            np.savez(only + ".part.npz", keys=np.array(keys), X=emb.X[rows], name=np.array(emb.name)); os.replace(only + ".part.npz", only)
            print("vectors written:", len(keys), only, flush=True); raise SystemExit(0)
        self.llama = install(); os.makedirs("out", exist_ok=True); self.e = engine(model, ctx)
        if not REPLAY: json.dump({"name": self.e.name, "settings": self.e.settings}, open("out/engine.json", "w"))
        self.model, self.bits = model, bits
        self.t0 = time.time(); self.stop = min(self.t0 + 60 * minutes, float(os.environ.get("MEM51_DEADLINE", "inf")))
        self.queue: list[list[dict[str, Any]]] = []; self.dropped = 0
        self.out: dict[str, Any] = Answers(self)
        self.full: list[str] = []                                           # answers that used all their tokens, so perhaps cut
        self.speed = {} if STUB else self.e.speed(words=300, new=9)
        print(self.e.name, getattr(self.e, "settings", {}), self.speed, "|", self.llama, flush=True)

    def block(self, jobs: Sequence[dict[str, Any]]) -> bool:
        """jobs: {id, prompt, mode "chat" or "odds", max_new}; read whole or not at all. False: time is up, nothing was taken."""
        assert not any(j.get("after") for j in jobs), "questions that depend on an answer are not part of these programs"
        if time.time() > self.stop:
            return False
        self.queue.append(list(jobs))
        return True

    def run(self, blocks: list[list[dict[str, Any]]]) -> None:
        todo = {j["id"]: j for b in blocks for j in b if not dict.__contains__(self.out, j["id"])}
        for mode in ("odds", "chat"):
            for m in sorted({j.get("max_new", 64) for j in todo.values() if j.get("mode", "chat") == mode}):
                js = [j for j in todo.values() if j.get("mode", "chat") == mode and j.get("max_new", 64) == m]; msgs = [[{"role": "user", "content": j["prompt"]}] for j in js]; t = time.time()
                got = [round(float(x), 3) for x in self.e.log_odds(msgs)] if mode == "odds" else [x.rsplit("</think>", 1)[-1].strip()[:20000 if STUB else 600] for x in self.e.chat(msgs, max_new=m)]
                if mode == "chat" and not STUB and not REPLAY and m > 8:
                    self.full += [j["id"] for j, x in zip(js, got) if len(self.e.tok(x, add_special_tokens=False)["input_ids"]) >= m - 1]
                for j, x in zip(js, got):
                    dict.__setitem__(self.out, j["id"], x)
                if not REPLAY: print(f"[{(time.time() - self.t0) / 60:5.1f} min] {len(js)} {'yes or no' if mode == 'odds' else 'answers'} in {time.time() - t:.0f} s", flush=True)

    def flush(self) -> None:
        blocks, self.queue = self.queue, []
        while blocks:
            if time.time() > self.stop:
                self.dropped += len(blocks); print(f"time is up: {len(blocks)} blocks in the queue are not read", flush=True); return
            n = size = 0
            while n < len(blocks) and (n == 0 or size + len(blocks[n]) <= GROUP[blocks[n][0].get("mode", "chat") if blocks[n] else "odds"]): size += len(blocks[n]); n += 1
            if REPLAY:
                n = 1
                try: self.run(blocks[:1])
                except Missing: self.dropped += 1
            else: self.run(blocks[:n]); time.sleep(SLOW)                      # SLOW: a stand-in that takes its time, to test the clock
            blocks = blocks[n:]

    def tell(self) -> None:
        self.flush(); print(f"[{(time.time() - self.t0) / 60:5.1f} min] {len(self.out)} answers", flush=True)

    def stat(self) -> dict[str, Any]:
        return {"model": self.model, "bits": self.bits, "file": self.e.name, "settings": getattr(self.e, "settings", {}), "speed": self.speed, "llama": self.llama, "minutes": round((time.time() - self.t0) / 60, 1), "answers at the token limit": sorted(self.full),
                "blocks not read, time was up": self.dropped, **{k: round(v, 1) for k, v in self.e.stat.items()}}
