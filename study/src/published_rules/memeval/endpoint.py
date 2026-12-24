"""A local OpenAI-style server, so that the original packages of other memory systems run with the same open language
model and the same embedding model as our re-implementations, without any key and without leaving the machine.

  POST /v1/chat/completions   answered by `answer(messages, max_new, schema)`; a JSON schema is passed on
  POST /v1/embeddings         answered by the embedding model of the harness (vectors of unit length)
  GET  /v1/models

The api key that a client sends is taken as the name of the system: calls, tokens and seconds are counted per name.
Requests that arrive together are answered in one batch.
"""
from __future__ import annotations

import base64
import json
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Sequence

import numpy as np

Answer = Callable[[list[list[dict[str, str]]], int, Any], list[str]]


def text_of(content: Any) -> str:
    """Message content as plain text (a string or a list of text parts)."""
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else str(content)


def close_json(s: str) -> tuple[str, bool]:
    """A JSON text that was cut off keeps its finished entries: an unfinished entry of a list is dropped, then the open
    brackets are closed. Returns (text, whether it was repaired)."""
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s.strip())
    try:
        json.loads(s, strict=False)
        return s, False
    except json.JSONDecodeError:
        pass
    stack, good, instr, esc = [], [], False, False
    for i, ch in enumerate(s):
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
            continue
        if ch == '"':
            instr = True
        elif ch in "[{":
            stack.append("]" if ch == "[" else "}")
            if ch == "[" or len(stack) == 1:
                good.append((i + 1, "".join(reversed(stack))))
        elif ch in "]}":
            if not stack or stack.pop() != ch:
                break
            good.append((i + 1, "".join(reversed(stack))))
        elif ch == "," and stack and (stack[-1] == "]" or len(stack) == 1):
            good.append((i, "".join(reversed(stack))))
    for i, tail in reversed(good):
        try:
            json.loads(s[:i] + tail, strict=False)
            return s[:i] + tail, True
        except json.JSONDecodeError:
            continue
    return s, False


def smallest(schema: dict[str, Any], defs: dict[str, Any] | None = None) -> Any:
    """The smallest value that a JSON schema allows (local tests of the path without a model)."""
    defs = defs if defs is not None else schema.get("$defs", {})
    if "$ref" in schema:
        return smallest(defs[schema["$ref"].rsplit("/", 1)[1]], defs)
    if "anyOf" in schema:
        return smallest(schema["anyOf"][-1], defs)
    if "enum" in schema:
        return schema["enum"][0]
    t = schema.get("type")
    if t == "object":
        return {k: smallest(schema["properties"][k], defs) for k in schema.get("required", [])}
    return {"array": [], "string": "x", "integer": 0, "number": 0, "boolean": False}.get(t)


def from_engine(engine: Any, enforces_schema: bool | None = None) -> Answer:
    """Answers of one of our engines. If the engine cannot enforce a schema, it is written into the prompt."""
    hard = type(engine).__name__ in ("VLLMEngine", "LlamaCppEngine") if enforces_schema is None else enforces_schema

    def answer(msgs: list[list[dict[str, str]]], max_new: int, schema: Any) -> list[str]:
        if schema is None or hard:
            return engine.chat(msgs, max_new=max_new, schema=schema)
        note = "\n\nAnswer with one JSON object" + ("." if schema == {"type": "object"} else
                                                    " that follows this schema:\n" + json.dumps(schema))
        return engine.chat([m[:-1] + [{**m[-1], "content": m[-1]["content"] + note}] for m in msgs], max_new=max_new)
    return answer


class Endpoint:
    """`with Endpoint(answer, embed) as e: ... e.url` serves on a free port of this machine until the block ends."""

    def __init__(self, answer: Answer, embed: Any = None, limit_new: int = 1500, wait: float = 0.02, model: str = "local",
                 log: Callable[[str], None] | None = None) -> None:
        self.answer, self.embed, self.limit, self.wait, self.model = answer, embed, limit_new, wait, model
        self.log = log
        self.use: dict[str, dict[str, float]] = {}
        self.last: list[dict[str, Any]] = []                  # the newest exchanges, for looking at outputs
        self.lock, self.elock = threading.Lock(), threading.Lock()
        self.q: queue.Queue[Any] = queue.Queue()
        ep = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any) -> None:
                pass

            def send(self, code: int, o: Any) -> None:
                b = json.dumps(o).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self) -> None:
                self.send(200, {"object": "list", "data": [{"id": ep.model, "object": "model"}]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                who = self.headers.get("Authorization", "").removeprefix("Bearer ").strip() or "nobody"
                try:
                    if self.path.endswith("/chat/completions"):
                        self.send(200, ep.chat(who, body))
                    elif self.path.endswith("/embeddings"):
                        self.send(200, ep.vectors(who, body))
                    else:
                        self.send(404, {"error": {"message": f"unknown path {self.path}"}})
                except Exception as e:                    # the client sees the reason, the server goes on
                    ep.count(who, errors=1)
                    self.send(400, {"error": {"message": repr(e)[:500], "type": "invalid_request_error"}})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"

    # ---- life -------------------------------------------------------------------------------------------
    def __enter__(self) -> "Endpoint":
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()
        return self

    def __exit__(self, *a: Any) -> None:
        self.q.put(None)
        self.srv.shutdown()
        self.srv.server_close()

    def count(self, who: str, **kw: float) -> None:
        with self.lock:
            u = self.use.setdefault(who, {"calls": 0, "words_in": 0, "words_out": 0, "seconds": 0.0, "embedded": 0,
                                          "repaired": 0, "errors": 0})
            for k, v in kw.items():
                u[k] += v

    # ---- language model ---------------------------------------------------------------------------------
    @staticmethod
    def schema(body: dict[str, Any]) -> Any:
        f = body.get("response_format") or {}
        if f.get("type") == "json_schema":
            return (f.get("json_schema") or {}).get("schema") or {"type": "object"}
        return {"type": "object"} if f.get("type") == "json_object" else None

    def chat(self, who: str, body: dict[str, Any]) -> dict[str, Any]:
        msgs = [{"role": "system" if m["role"] in ("system", "developer") else m["role"], "content": text_of(m.get("content"))}
                for m in body["messages"]]
        want = body.get("max_completion_tokens") or body.get("max_tokens") or self.limit
        name = ((body.get("response_format") or {}).get("json_schema") or {}).get("name")
        sc = self.schema(body)
        t, box = time.time(), queue.Queue()
        self.q.put((msgs, min(int(want), self.limit), sc, name, box))
        out = box.get()
        if isinstance(out, Exception):
            raise out
        fixed = False
        if sc is not None:
            out, fixed = close_json(out)
        a, b = sum(len(m["content"].split()) for m in msgs), len(out.split())
        self.count(who, calls=1, words_in=a, words_out=b, seconds=time.time() - t, repaired=int(fixed))
        self.last = self.last[-400:] + [{"who": who, "schema": name, "system": msgs[0]["content"][:200], "prompt": msgs[-1]["content"], "out": out}]
        return {"id": "local", "object": "chat.completion", "created": int(time.time()), "model": self.model,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": out}}],
                "usage": {"prompt_tokens": a, "completion_tokens": b, "total_tokens": a + b}}

    def _worker(self) -> None:
        while True:
            x = self.q.get()
            if x is None:
                return
            items, end = [x], time.time() + self.wait
            while time.time() < end and len(items) < 64:
                try:
                    y = self.q.get(timeout=max(0.0, end - time.time()))
                except queue.Empty:
                    break
                if y is None:
                    return
                items.append(y)
            groups: dict[str, list[Any]] = {}
            for it in items:
                groups.setdefault(json.dumps([it[1], it[2]], sort_keys=True), []).append(it)
            for g in groups.values():
                try:
                    outs: Sequence[Any] = self.answer([it[0] for it in g], g[0][1], g[0][2])
                except Exception as e:
                    outs = [e] * len(g)
                for it, o in zip(g, outs):
                    it[4].put(o)

    # ---- embedding model --------------------------------------------------------------------------------
    def vectors(self, who: str, body: dict[str, Any]) -> dict[str, Any]:
        x = body["input"]
        texts = [x] if isinstance(x, str) else list(x)
        if any(not isinstance(t, str) for t in texts):
            raise ValueError("this server embeds texts, not token numbers")
        with self.elock:
            V = np.asarray(self.embed(texts), np.float32)
        self.count(who, embedded=len(texts))
        enc = (lambda v: base64.b64encode(v.tobytes()).decode()) if body.get("encoding_format") == "base64" else (lambda v: v.tolist())
        return {"object": "list", "model": self.model, "usage": {"prompt_tokens": 0, "total_tokens": 0},
                "data": [{"object": "embedding", "index": i, "embedding": enc(v)} for i, v in enumerate(V)]}
