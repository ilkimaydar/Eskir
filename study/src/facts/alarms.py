"""How many ordinary turns does a rule close that ends an old note when a similar new one arrives?
Rule: every turn is compared with its ten nearest turns of EARLIER SESSIONS of the same history; those with cosine >= threshold are
closed. Second form: closed only if the two turns also differ in a number or a name. No model reads anything.
Usage: python3 alarms.py OUT [--jobs 6] [--stub]"""
import hashlib, json, os, re, sys, time
import multiprocessing as mp
import numpy as np
import loaders as L

OUT = sys.argv[1]; JOBS = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6; STUB = "--stub" in sys.argv
NEAR, TH = 10, [round(.5 + .05 * i, 2) for i in range(8)]; T0 = time.time(); SEED = "20261224"
h = lambda *a: int(hashlib.sha256("|".join(map(str, (SEED, *a))).encode()).hexdigest()[:12], 16)

# ------------------------------------------------------------------------------------------------------------- vectors
ID, REV, FILE = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "onnx/model_quint8_avx2.onnx"
_S = {}
def _init(model, tok):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
    _S["s"] = ort.InferenceSession(model, o, providers=["CPUExecutionProvider"]); _S["t"] = Tokenizer.from_file(tok); _S["t"].enable_truncation(256); _S["t"].no_padding(); _S["i"] = {i.name for i in _S["s"].get_inputs()}
def _enc(texts):
    e = _S["t"].encode_batch(texts); n = max(len(x.ids) for x in e); ids, att = np.zeros((len(e), n), np.int64), np.zeros((len(e), n), np.int64)
    for r, x in enumerate(e): ids[r, :len(x.ids)], att[r, :len(x.ids)] = x.ids, 1
    f = {"input_ids": ids, "attention_mask": att}
    if "token_type_ids" in _S["i"]: f["token_type_ids"] = np.zeros_like(ids)
    y = _S["s"].run(None, f)[0]
    if y.ndim == 3: w = att[:, :, None].astype(np.float32); y = (y * w).sum(1) / w.sum(1)
    return (y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)).astype(np.float32)
def embed(texts):
    if STUB:                                                                     # words hashed into 256 places: tests only
        X = np.zeros((len(texts), 256), np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()): X[i, h(w) % 256] += 1
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9), "stub"
    from huggingface_hub import hf_hub_download
    m, t = hf_hub_download(ID, FILE, revision=REV), hf_hub_download(ID, "tokenizer.json", revision=REV); o = np.argsort([len(x) for x in texts], kind="stable"); B = [o[i:i + 32] for i in range(0, len(o), 32)]; X = np.zeros((len(texts), 384), np.float32)
    with mp.get_context("spawn").Pool(JOBS, _init, (m, t)) as p:
        for k, (b, y) in enumerate(zip(B, p.imap(_enc, [[texts[i] for i in b] for b in B], 4))):
            X[b] = y
            if k % 500 == 0: print(f"vectors {k * 32} of {len(texts)}, {time.time() - T0:.0f} s", flush=True)
    return X, hashlib.sha256(open(m, "rb").read()).hexdigest()

# ------------------------------------------------------------------------------------------------------------ histories
class Texts:
    def __init__(s): s.ix, s.all = {}, []
    def add(s, t):
        if t not in s.ix: s.ix[t] = len(s.all); s.all.append(t)
        return s.ix[t]
def histories(X):
    """set -> list of histories; a history = (cluster, text rows, session numbers in order of time, labelled as evidence)"""
    H = {}; lab = lambda b, d: {i for q in b["questions"] if q["did"] == d["did"] for i, _ in q["evidence"]}
    def one(d, ev, keep): return [(X.add(t["text"]), n, t["tid"] in ev or s["sid"] in ev, t["speaker"]) for n, s in enumerate(sorted(d["sessions"], key=lambda s: s["when"])) for t in s["turns"] if keep(t) and t["text"].strip()]
    pack = lambda c, r: (c, np.array([x[0] for x in r]), np.array([x[1] for x in r]), np.array([x[2] for x in r], bool))
    b = L.parse_longmemeval(json.loads(L.fetch("longmemeval_s"))); H["LongMemEval-S, user turns"] = [pack(d["did"], one(d, lab({"questions": [q]}, d), lambda t: t["speaker"] == "user")) for d, q in zip(b["dialogues"], b["questions"])]; del b
    b = L.parse_locomo(json.loads(L.fetch("locomo"))); H["LoCoMo, both speakers"], H["LoCoMo, one speaker"] = [], []
    for d in b["dialogues"]:
        ev = lab(b, d); H["LoCoMo, both speakers"].append(pack(d["did"], one(d, ev, lambda t: True)))
        for sp in sorted({t["speaker"] for s in d["sessions"] for t in s["turns"]}): H["LoCoMo, one speaker"].append(pack(d["did"], one(d, ev, lambda t, sp=sp: t["speaker"] == sp)))
    b = L.parse_rumba(L.stream_records("rumba_en")); ch = {"questions": [q | {"evidence": q["evidence"] + [[i, "end"] for i in q["ended_by"]]} for q in b["questions"] if q["qtype"] in ("UpdatingInfo", "DeleteInfo")]}
    H["RUMBA, user turns"] = [pack(d["did"], one(d, lab(ch, d), lambda t: t["speaker"] == "user")) for d in b["dialogues"]]
    return H
def mixed(Hs, times=4):
    """Histories made like LongMemEval's: the same number of sessions, but each taken from another dialogue as far as there are
    enough dialogues (never more from one than needed). No turn meets more of its own person than the mixture brings."""
    S = {}
    for c, r, n, e in Hs:
        for k in np.unique(n): S.setdefault(c, []).append((c, r[n == k], e[n == k]))
    C = sorted(S); out = []
    for rep in range(times):
        for j, (c, r, n, e) in enumerate(Hs):
            m = len(np.unique(n)); per = -(-m // len(C)); take = [x for d in sorted(C, key=lambda d: h("mix", rep, j, d)) for x in sorted(S[d], key=lambda x: h("s", rep, j, d, x[1][0]))[:per]]
            take = sorted(take, key=lambda x: h("pick", rep, j, x[0], x[1][0]))[:m]
            out.append((f"mix{rep}/{j}", np.concatenate([x[1] for x in take]), np.concatenate([np.full(len(x[1]), i) for i, x in enumerate(take)]), np.concatenate([x[2] for x in take])))
    return out
def strongest(V, n, differ, near=NEAR):
    """For every turn: the highest cosine with a later-session turn that has it among its `near` nearest earlier ones; the same among
    pairs that differ in a number or a name; and who that later turn is. -1 if there is none."""
    S = V @ V.T; N = len(n); A, B, who = np.full(N, -1., np.float32), np.full(N, -1., np.float32), np.full(N, -1)
    first = np.searchsorted(n, n, side="left")                                   # turns before this place belong to earlier sessions
    for j in range(N):
        m = first[j]
        if m == 0: continue
        s = S[j, :m]; top = np.argpartition(-s, near - 1)[:near] if m > near else np.arange(m)
        for i in top:
            if s[i] > A[i]: A[i], who[i] = s[i], j
            if s[i] > B[i] and differ(i, j): B[i] = s[i]
    return A, B, who
_NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())} | {"once": "1", "twice": "2"}
def values(t):                                                                   # numbers and capitalised words inside a sentence, as in qtime/rules.py
    num = {m.replace(",", "") for m in re.findall(r"\d[\d,]*(?:[.:]\d+)?", t)} | {_NUM[w] for w in re.findall(r"[a-z]+", t.lower()) if w in _NUM}; cap = set()
    for s in re.split(r"(?<=[.!?])\s+|\n+", t): cap |= {x for x in re.findall(r"[A-Za-z][\w'\-]*", s)[1:] if x[0].isupper() and x not in ("I", "I'm", "I've", "I'll", "I'd")}
    return frozenset(num), frozenset(cap)
G = {}
def work(a):
    name, k = a; c, r, n, e = G["H"][name][k]; o = np.argsort(n, kind="stable"); r, n, e = r[o], n[o], e[o]; val = [G["val"][i] for i in r]
    A, B, who = strongest(G["V"][r], n, lambda i, j: val[i] != val[j]); return name, k, c, r, n, e, A, B, who
def share(rows, col, th, ordinary, words, most=None, long=0):
    """closed share, one number per history, then over histories; interval from 5,000 resamples of the clusters"""
    num, den, cl = [], [], []
    for _, _, c, r, n, e, A, B, _ in rows:
        k = np.arange(len(r)) < (most or 10 ** 9)                                # first `most` turns only: the caller recomputes on cut histories
        w = k & (~e if ordinary else True) & (words[r] >= long); x = (A if col == "A" else B)[w] >= th; num.append(x.sum()); den.append(w.sum()); cl.append(c)
    num, den, u, ix = np.array(num, float), np.array(den, float), *np.unique(cl, return_inverse=True); P, Q = np.bincount(ix, num), np.bincount(ix, den); g = np.random.default_rng(1); b = g.integers(0, len(u), (5000, len(u))); z = P[b].sum(1) / np.maximum(Q[b].sum(1), 1)
    return [round(float(P.sum() / max(Q.sum(), 1)), 4), round(float(np.quantile(z, .025)), 4), round(float(np.quantile(z, .975)), 4), int(Q.sum()), len(u)]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); X = Texts(); H = histories(X); print({k: (len(v), sum(len(x[1]) for x in v)) for k, v in H.items()}, "different texts", len(X.all), f"{time.time() - T0:.0f} s", flush=True)
    V, sha = embed(X.all); val = [values(t) for t in X.all]; words = np.array([len(t.split()) for t in X.all]); base = list(H)
    for k in base[1:]: H[k + ", mixed"] = mixed(H[k])
    cut = 200
    for k in base: H[k + f", first {cut} turns"] = [(c, r[:cut], n[:cut], e[:cut]) for c, r, n, e in H[k]]
    G.update(H=H, V=V, val=val); R = {}
    with mp.get_context("fork").Pool(JOBS) as p:
        for x in p.imap_unordered(work, [(k, i) for k in H for i in range(len(H[k]))], 4): R.setdefault(x[0], []).append(x)
    T = {}
    for k in H:
        rows = sorted(R[k], key=lambda x: x[1]); T[k] = {"histories": len(rows), "turns_per_history_median": int(np.median([len(x[3]) for x in rows])), "words_per_turn_median": int(np.median(np.concatenate([words[x[3]] for x in rows]))),
            **{nm: {str(t): share(rows, c, t, o, words, long=lg) for t in TH} for nm, c, o, lg in (("ordinary turns, cosine only", "A", True, 0), ("all turns, cosine only", "A", False, 0), ("ordinary turns, cosine and another number or name", "B", True, 0), ("ordinary turns of 10 words and more, cosine only", "A", True, 10))}}
        print(k, {t: T[k]["ordinary turns, cosine only"][str(t)][:3] for t in (.5, .6, .7, .8)}, f"{time.time() - T0:.0f} s", flush=True)
    ex = {}
    for k in base:                                                               # for reading: are these closings right?
        for lo, hi in ((.6, .7), (.7, .8), (.8, 1.01)):
            c = [(h("ex", k, x[1], i), X.all[x[3][i]], X.all[x[3][x[8][i]]], round(float(x[6][i]), 3)) for x in R[k] for i in np.flatnonzero((x[6] >= lo) & (x[6] < hi) & ~x[5])]; ex[f"{k} {lo} to {min(hi, 1.0)}"] = [[a[:260], b[:260], s] for _, a, b, s in sorted(c)[:25]]
    np.savez_compressed(os.path.join(OUT, "turns.npz"), **{re.sub(r"\W+", "_", k) + "_" + f: np.concatenate([np.asarray(x[j]).astype(tp) for x in sorted(R[k], key=lambda x: x[1])]) for k in base for f, j, tp in (("max", 6, np.float16), ("maxdiff", 7, np.float16), ("evidence", 5, bool))}, **{re.sub(r"\W+", "_", k) + "_history": np.concatenate([np.full(len(x[3]), x[1], np.int16) for x in sorted(R[k], key=lambda x: x[1])]) for k in base})
    json.dump(ex, open(os.path.join(OUT, "examples.json"), "w"), ensure_ascii=False)
    json.dump({"model": f"{ID}@{REV[:10]} {FILE}", "model_sha256": sha, "near": NEAR, "columns": ["share", "low", "high", "turns", "clusters"], "different_texts": len(X.all), "seconds": round(time.time() - T0), "sets": T, "loaders_sha256": hashlib.sha256(open("loaders.py", "rb").read()).hexdigest()}, open(os.path.join(OUT, "result.json"), "w"), indent=1)
    print("done", round(time.time() - T0), "s")
