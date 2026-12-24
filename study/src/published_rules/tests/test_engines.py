"""The engines without their libraries: small stand-ins for vllm, llama_cpp and the tokenizer check the protocol."""
from __future__ import annotations

import json
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memeval import llm                                                       # noqa: E402

TOK = '''
class Tok:
    """One token per word; the text of a chat is its last message."""
    vocab = {}
    def apply_chat_template(self, m, tokenize, add_generation_prompt, **kw):
        assert tokenize is False and add_generation_prompt
        return m[-1]["content"]
    def __call__(self, texts, add_special_tokens):
        one = isinstance(texts, str)
        f = lambda t: [self.vocab.setdefault(w, len(self.vocab)) for w in (t.split(" ") if t.strip() else [t])]
        r = [f(t) for t in ([texts] if one else texts)]
        return {"input_ids": r[0] if one else r}
    def words(self, ids):
        back = {i: w for w, i in self.vocab.items()}
        return [back[i] for i in ids]
'''
FAKE_VLLM = TOK + '''
import sys
T = Tok()
class SamplingParams:
    def __init__(self, **kw): self.__dict__.update(kw)
class LP:
    def __init__(self, w, p): self.decoded_token, self.logprob = w, p
class O: pass
class LLM:
    def __init__(self, **kw):
        if kw["model"].startswith("allenai"): raise RuntimeError("no such model here")
        print("INFO noise on the same stream " * 50)
    def get_tokenizer(self): return T
    def generate(self, prompts, sp, use_tqdm):
        out = []
        for p in prompts:
            w = T.words(p["prompt_token_ids"]); c, r = O(), O()
            c.text = " " + ("{}" if getattr(sp, "structured_outputs", None) else w[-1]) + " "
            c.token_ids = [0] * sp.max_tokens
            c.logprobs = [{1: LP(" Yes", -0.1), 2: LP("no", -3.1), 3: LP("maybe", -5.0)}] if getattr(sp, "logprobs", None) else None
            r.outputs = [c]; out.append(r)
        return out
'''


def _user(*texts):
    return [[{"role": "user", "content": t}] for t in texts]


@pytest.fixture
def python(tmp_path):
    d = tmp_path / "lib" / "vllm"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text(FAKE_VLLM)
    (d / "sampling_params.py").write_text("class StructuredOutputsParams:\n    def __init__(self, json): self.json = json\n")
    w = tmp_path / "python"
    w.write_text(f"#!/bin/sh\nPYTHONPATH={tmp_path / 'lib'} exec {sys.executable} -B \"$@\"\n")
    w.chmod(0o755)
    return str(w)


def test_vllm_worker_protocol(python, tmp_path):
    c = str(tmp_path / "cache.jsonl")
    v = llm.VLLMEngine("qwen3-8b", python, cache_path=c, work=str(tmp_path / "w"), start_limit=30, max_ctx=12, log=lambda s: None)
    assert v.chat(_user("say one", "say two", "say one"), 4) == ["one", "two", "one"]
    assert v.stat["calls"] == 3 and v.stat["cached"] == 1
    assert v.chat(_user(" ".join(["long"] * 50 + ["end"])), 4) == ["end"] and v.stat["tok_in"] == 2 + 2 + 8     # cut to 12 - 4
    assert v.stat["cut"] == 1
    assert v.chat(_user("say one"), 4, schema={"type": "object"}) == ["{}"]                     # another key than without schema
    assert v.log_odds(_user("say one")) == [pytest.approx(3.0)]
    v.close()
    w = llm.VLLMEngine("qwen3-8b", python, cache_path=c, work=str(tmp_path / "w"), start_limit=30, log=lambda s: None)
    n = w.n
    assert w.chat(_user("say two"), 4) == ["two"] and w.log_odds(_user("say one")) == [pytest.approx(3.0)] and w.n == n    # from the file
    w.close()
    with pytest.raises(RuntimeError, match="no such model here"):
        llm.VLLMEngine("olmo3-7b", python, work=str(tmp_path / "w2"), start_limit=30, log=lambda s: None)


def test_llama_cpp_engine(monkeypatch, tmp_path):
    ns: dict = {}
    exec(TOK, ns)
    tok = ns["Tok"]()
    seen = []

    class Llama:
        def __init__(self, **kw):
            assert kw["n_threads_batch"] >= kw["n_threads"] >= 1 and kw["model_path"].endswith("Qwen3-0.6B-Q8_0.gguf")

        def create_completion(self, prompt, max_tokens, temperature, top_k, grammar=None, logits_processor=()):
            assert temperature == 0.0 and top_k == 1
            seen.append(tok.words(prompt))
            s = np.full(200, -9.0, np.float32)
            s[tok.vocab.get("yes", 150)] = 2.0
            for f in logits_processor:
                s = f(None, s)
            return {"choices": [{"text": " {} " if grammar else " " + tok.words(prompt)[-1]}], "usage": {"completion_tokens": 1}}

    class Grammar:
        made = []

        @classmethod
        def from_json_schema(cls, s, verbose):
            cls.made.append(s)
            return s
    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=Llama, LlamaGrammar=Grammar, LogitsProcessorList=list))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(
        from_pretrained=lambda *a, **k: tok)))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, revision: str(tmp_path / name))
    e = llm.LlamaCppEngine("qwen3-0.6b", max_ctx=20, log=lambda s: None)
    assert e.chat(_user("b two", "a one"), 4) == ["two", "one"]
    assert seen[0] == ["b", "two"] or seen[0] == ["a", "one"]
    assert e.chat(_user("b two", "a one"), 4, schema={"type": "object"}) == ["{}", "{}"] and len(Grammar.made) == 1
    assert e.log_odds(_user("is it so"))[0] == pytest.approx(11.0 - np.log(5) + np.log(5), abs=2.0)
    assert e.log_odds(_user("is it so"))[0] > 5
    v = e.speed(words=26, new=3)
    assert v["read_tokens_per_s"] > 0


def test_speed_and_log_odds_of_the_stub():
    e = llm.StubEngine(script=lambda m: "yes" if "good" in m[-1]["content"] else "no")
    assert e.log_odds(_user("good", "bad")) == [4.0, -4.0] and e.stat["calls"] == 2
    e.log_odds(_user("good"))
    assert e.stat["cached"] == 1
    assert e.speed()["read_tokens_per_s"] > 0


def test_cache_key_is_unchanged_without_a_schema():
    e = llm.StubEngine()
    import hashlib
    m = _user("x")[0]
    old = hashlib.sha256(json.dumps([e.name, e.settings, m, 5], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]
    assert e.key(m, 5) == old != e.key(m, 5, {"a": 1})


def test_long_sessions_are_shortened():
    import datetime as dt

    from memeval.extract import session_text
    from memeval.schema import Session, Turn
    from memeval.text import count_tokens
    s = Session("s", dt.datetime(2024, 1, 1), tuple(Turn(f"t{i}", "user" if i % 2 == 0 else "assistant", "This is a sentence of eight plain words. " * 80)
                                                    for i in range(40)))
    t = session_text(s, whole=3000)
    assert count_tokens(t) <= 3000 and t.count("\n") == 39
