"""Embedding models behind one interface: unit vectors, cached by text, the same for every method."""
from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

from .text import words


def unit(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.where(n > 0, n, 1.0)).astype(np.float32)


class HashEmbedder:
    """Deterministic stand-in for tests: signed feature hashing of words, word pairs and letter trigrams.
    It has lexical similarity only. No result of our experiments may come from it."""

    name = "hash-embedder (tests only)"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def raw(self, texts: Sequence[str], kind: str) -> np.ndarray:
        X = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            w = words(t)
            feats = [("w:" + x, 1.0) for x in w] + [("b:" + a + " " + b, 0.5) for a, b in zip(w, w[1:])]
            s = re.sub(r"[^a-z0-9]+", " ", t.lower())
            feats += [("t:" + s[j:j + 3], 0.15) for j in range(max(0, len(s) - 2))]
            for f, v in feats:
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                X[i, h % self.dim] += v if (h >> 40) & 1 else -v
        return unit(X)


class SentenceTransformerEmbedder:
    """sentence-transformers model at a pinned revision. `query_prefix` is what the model card asks for."""

    def __init__(self, model_id: str, revision: str, query_prefix: str = "", batch: int = 128,
                 max_len: int = 512, device: str | None = None) -> None:
        import torch
        from sentence_transformers import SentenceTransformer
        self.name = f"{model_id}@{revision[:10]}"
        self.prefix, self.batch = query_prefix, batch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_id, revision=revision, device=dev, trust_remote_code=False)
        self.model.max_seq_length = min(max_len, self.model.max_seq_length or max_len)
        if dev == "cuda":
            self.model.half()
        get = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get())

    def raw(self, texts: Sequence[str], kind: str) -> np.ndarray:
        t = [self.prefix + x for x in texts] if kind == "query" else list(texts)
        X = self.model.encode(t, batch_size=self.batch, convert_to_numpy=True, normalize_embeddings=True,
                              show_progress_bar=False)
        return unit(np.asarray(X, np.float32))


class OnnxMiniLM:
    """all-MiniLM-L6-v2 as the 8-bit ONNX file of its own repository, for CPU runs: mean pooling, unit length.
    `source` is a local folder with model.onnx and tokenizer.json, or None for Hugging Face at the pinned revision."""

    ID, REV = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    FILE = "onnx/model_quint8_avx2.onnx"
    dim = 384

    def __init__(self, source: str | None = None, max_len: int = 256, threads: int | None = None, batch: int = 32) -> None:
        import os

        import onnxruntime as ort
        from tokenizers import Tokenizer
        if source:
            model, tok = f"{source}/model.onnx", f"{source}/tokenizer.json"
        else:
            from huggingface_hub import hf_hub_download
            model = hf_hub_download(self.ID, self.FILE, revision=self.REV)
            tok = hf_hub_download(self.ID, "tokenizer.json", revision=self.REV)
        with open(model, "rb") as f:
            self.sha256 = hashlib.sha256(f.read()).hexdigest()
        src = source or f"{self.ID}@{self.REV[:10]} {self.FILE.split('/')[-1]}"
        self.name = f"{src} sha256 {self.sha256[:12]}"
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads or os.cpu_count() or 1
        self.sess = ort.InferenceSession(model, o, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.tok = Tokenizer.from_file(tok)
        self.tok.enable_truncation(max_len)
        self.tok.no_padding()
        self.batch = batch

    def raw(self, texts: Sequence[str], kind: str) -> np.ndarray:
        enc = self.tok.encode_batch(list(texts))
        order = np.argsort([len(e.ids) for e in enc], kind="stable")
        out = np.zeros((len(enc), self.dim), np.float32)
        for a in range(0, len(order), self.batch):
            ix = order[a:a + self.batch]
            n = max(len(enc[i].ids) for i in ix)
            ids, att = np.zeros((len(ix), n), np.int64), np.zeros((len(ix), n), np.int64)
            for r, i in enumerate(ix):
                m = len(enc[i].ids)
                ids[r, :m], att[r, :m] = enc[i].ids, 1
            feed = {"input_ids": ids, "attention_mask": att}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            h = self.sess.run(None, feed)[0]
            w = att[:, :, None].astype(np.float32)
            out[ix] = (h * w).sum(1) / w.sum(1)
        return unit(out)


class Cached:
    """Memoises an embedder by text; `warm` embeds many texts at once so that ingest itself costs no model call."""

    def __init__(self, model) -> None:
        self.model, self.name, self.dim = model, model.name, model.dim
        self.row: dict[tuple[str, str], int] = {}
        self.X = np.zeros((1024, self.dim), np.float32)
        self.n = 0

    def warm(self, texts: Sequence[str], kind: str = "passage", chunk: int = 20000, log=None) -> int:
        new = sorted({t for t in texts if (kind, t) not in self.row}, key=lambda t: (len(t), t))
        for a in range(0, len(new), chunk):
            part = new[a:a + chunk]
            V = self.model.raw(part, kind)
            while self.n + len(part) > len(self.X):
                self.X = np.vstack([self.X, np.zeros_like(self.X)])
            self.X[self.n:self.n + len(part)] = V
            for j, t in enumerate(part):
                self.row[(kind, t)] = self.n + j
            self.n += len(part)
            if log:
                log(f"embedded {a + len(part)} of {len(new)} new texts")
        return len(new)

    def __call__(self, texts: Sequence[str], kind: str = "passage") -> np.ndarray:
        self.warm(texts, kind)
        return self.X[[self.row[(kind, t)] for t in texts]] if texts else np.zeros((0, self.dim), np.float32)


# ---- added for the GPU job (PLAN_SEALED_AMENDMENT_2.md, point 3c): vectors that a first process has computed with the same model file are read from a file and not computed again
import os as _os                                                          # noqa: E402

if _os.environ.get("MEM50_VECTORS"):
    _Plain = Cached

    class Cached(_Plain):                                                 # type: ignore[no-redef]
        def __init__(self, model) -> None:
            super().__init__(model)
            z = np.load(_os.environ["MEM50_VECTORS"])
            assert str(z["name"]) == self.name, "vectors of another model"
            self.known, self.V = {k: i for i, k in enumerate(z["keys"].tolist())}, z["X"]

        def warm(self, texts, kind="passage", chunk=20000, log=None) -> int:
            f = lambda t: self.known.get(hashlib.sha1((kind + "|" + t).encode()).hexdigest())        # noqa: E731
            hit = [(t, i) for t in sorted({t for t in texts if (kind, t) not in self.row}) for i in [f(t)] if i is not None]
            while self.n + len(hit) > len(self.X):
                self.X = np.vstack([self.X, np.zeros_like(self.X)])
            if hit:
                self.X[self.n:self.n + len(hit)] = self.V[[i for _, i in hit]]
                self.row.update({(kind, t): self.n + j for j, (t, _) in enumerate(hit)}); self.n += len(hit)
            return super().warm(texts, kind, chunk, log)
