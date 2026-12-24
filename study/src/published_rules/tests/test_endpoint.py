"""The local OpenAI-style server: protocol, batching, repair of cut JSON, counts per system."""
from __future__ import annotations

import base64
import json
import os
import sys
import threading
import urllib.request

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memeval.embed import Cached, HashEmbedder                                # noqa: E402
from memeval.endpoint import Endpoint, close_json, from_engine, smallest      # noqa: E402
from memeval.llm import StubEngine                                            # noqa: E402


def post(url, path, body, key="tester"):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=20) as f:
            return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_chat_embeddings_and_counts():
    sizes = []

    def answer(msgs, max_new, schema):
        sizes.append(len(msgs))
        return [json.dumps({"echo": m[-1]["content"], "new": max_new}) if schema else m[-1]["content"].upper() for m in msgs]
    emb = Cached(HashEmbedder())
    with Endpoint(answer, emb, limit_new=50, wait=0.3) as e:
        got = {}

        def one(i):
            got[i] = post(e.url, "/chat/completions", {"model": "x", "messages": [{"role": "user", "content": f"hi {i}"}]}, key=f"sys{i % 2}")
        ts = [threading.Thread(target=one, args=(i,)) for i in range(6)]
        [t.start() for t in ts], [t.join() for t in ts]
        assert all(got[i][1]["choices"][0]["message"]["content"] == f"HI {i}" for i in range(6)) and len(sizes) <= 2
        s, o = post(e.url, "/chat/completions", {"max_tokens": 9999, "response_format": {"type": "json_object"},
                                                 "messages": [{"role": "developer", "content": "x"}, {"role": "user", "content": [{"type": "text", "text": "p"}]}]})
        assert json.loads(o["choices"][0]["message"]["content"]) == {"echo": "p", "new": 50}
        s, o = post(e.url, "/embeddings", {"input": ["a b", "c d"], "encoding_format": "base64"})
        v = np.frombuffer(base64.b64decode(o["data"][1]["embedding"]), np.float32)
        assert np.allclose(v, emb(["c d"])[0]) and np.allclose(post(e.url, "/embeddings", {"input": "a b"})[1]["data"][0]["embedding"], emb(["a b"])[0])
        assert post(e.url, "/embeddings", {"input": [[1, 2]]})[0] == 400 and post(e.url, "/nothing", {})[0] == 404
        assert e.use["sys0"]["calls"] == 3 and e.use["tester"]["embedded"] == 3 and e.use["tester"]["errors"] == 1


def test_an_error_of_the_model_reaches_the_client():
    def answer(msgs, max_new, schema):
        raise RuntimeError("model fell over")
    with Endpoint(answer) as e:
        s, o = post(e.url, "/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
        assert s == 400 and "fell over" in o["error"]["message"]


@pytest.mark.parametrize("cut,want,fixed", [
    ('{"a": [1, 2]}', {"a": [1, 2]}, False),
    ('```json\n{"a": 1}\n```', {"a": 1}, False),
    ('{"m": [{"t": "x, y", "u": 1}, {"t": "z', {"m": [{"t": "x, y", "u": 1}]}, True),
    ('{"m": [{"t": "x"}, {"t": "z"}', {"m": [{"t": "x"}, {"t": "z"}]}, True),
    ('{"m": [', {"m": []}, True),
    ('{"a": 1, "b": tru', {"a": 1}, True),
])
def test_cut_json_is_closed(cut, want, fixed):
    s, f = close_json(cut)
    assert json.loads(s) == want and f == fixed


def test_schema_goes_into_the_prompt_if_the_engine_cannot_enforce_it():
    seen = []
    e = StubEngine(script=lambda m: seen.append(m[-1]["content"]) or "{}")
    a = from_engine(e)
    a([[{"role": "user", "content": "do it"}]], 10, {"type": "object", "properties": {"zebra": {"type": "string"}}})
    a([[{"role": "user", "content": "do it"}]], 10, None)
    assert "zebra" in seen[0] and seen[1] == "do it"


def test_smallest_instance():
    s = {"$defs": {"E": {"type": "object", "properties": {"n": {"type": "string"}, "o": {"type": "integer"}}, "required": ["n"]}}, "type": "object",
         "properties": {"e": {"$ref": "#/$defs/E"}, "l": {"type": "array"}, "z": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, "required": ["e", "l", "z"]}
    assert smallest(s) == {"e": {"n": "x"}, "l": [], "z": None}
