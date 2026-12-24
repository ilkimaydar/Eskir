"""Rebuilds the five memories that each of the seven rules of StaleBench showed for its 468 questions (run MEM-17f). The cells of the run as one program; the functions stand in stale_lists.py.
Usage: python3 run_stale_lists.py lists.json      needs sentence-transformers; a few minutes. Then stale_readers.py compares the lists with the published prompts."""
import sys

import numpy as np

from stale_lists import lists

import hashlib, json, os, platform, time, urllib.request
T0 = time.time()
BASE = "https://raw.githubusercontent.com/thenexuslab/stalebench-release/724fccc1ec4caec10b937d7e63159b4f8da7e6e5/release/"
SHA = {'statements': '426af840f15252b1bccd892edacc2df24c2ef3002a3f812d2ed5091c1a97dcc4', 'queries': '3f61ba055a1e6a813b49a07fe2e86747a341bb9c75a6b90240235c47aa5ce093', 'key': 'd4225af55c30dcae833779c7608040bef38febff70d0ac4ed1dccee51365d028'}
def get(name):
    for wait in (2, 5, 15, 0):
        try: b = urllib.request.urlopen(BASE + name + "_anchored_test.jsonl", timeout=60).read(); break
        except Exception as e:
            print("again after", repr(e)[:120])
            if not wait: raise
            time.sleep(wait)
    h = hashlib.sha256(b).hexdigest(); print(name, len(b), "bytes", h); assert h == SHA[name], "not the file of the plan"
    return [json.loads(x) for x in b.decode().splitlines()]
S, Q, K = get("statements"), get("queries"), get("key")
import sentence_transformers, torch
torch.set_num_threads(2)
MODEL, REV = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
m = sentence_transformers.SentenceTransformer(MODEL, revision=REV, device="cpu")
emb = lambda t: m.encode(t, batch_size=128, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
E, Qe = emb([s["text"] for s in S]), emb([q["question"] for q in Q])
R, slots = lists(S, Q, K, E, Qe)
print("slots", slots, "(their README: 995 for all statements, 513 for the threshold, 467 for exact names, 468 for the labels)")
RESULT = {"name": "MEM-17f_stale_lists", "model": MODEL, "revision": REV, "versions": {"sentence_transformers": sentence_transformers.__version__, "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()}, "slots": slots, "lists": R, "seconds": round(time.time() - T0, 1)}
with open(sys.argv[1] if len(sys.argv) > 1 else "lists.json", "w", encoding="utf-8") as f: json.dump(RESULT, f, separators=(",", ":"))
