"""Loaders of the public data sets for the agent-memory paper (code MEM).

What it does: downloads a file from its official address, checks size and SHA-256, parses it into one plain form, and
measures how many questions rest on a statement that was replaced by a later one.
Needs: Python 3.10 or newer, standard library only; pyarrow (or pandas) only for the parquet files.

Common form of a data set (dict):
  dialogues  [{did, sessions: [{sid, when, turns: [{tid, speaker, text}]}]}]     when = ISO time the session took place
  questions  [{qid, did, cluster, qtype, text, gold, answerable, asked_at, evidence: [[tid or sid, role]],
               outdated_values, future_values, flags}]                           role = current | superseded | future
             ended_by = the turns that say that a fact ended (Memora, RUMBA): not outdated themselves, a reader needs them.
             outdated_values held before asked_at, future_values were stated or began to hold only later. rubric = the source's
             own check questions, untouched (Memora, BEAM).
  facts      [{fid, did, key, value, valid_from, valid_to, known_from, closed_by, status}]
               valid_to None = still open; interval is half open [valid_from, valid_to)
The roles are the ones of baselines/memeval/schema.py, so a bundle can be turned into its classes field by field.

Time rules (they matter for point-in-time tests):
  LongMemEval  a question counts as asked at 23:59:59 of its day. The stated minute is not reliable: evidence of 43 of
               the 500 oracle questions is dated later on the same day, and the authors say that the question follows the
               last session of that day (GitHub issue 8 of xiaowu0162/LongMemEval).
  LoCoMo       no question date exists; the last session's day is used.
  HaluMem      questions hang on a session; asked_at = end of that session, so later sessions are the future.
  Memora       the question date is given (day); operations of the same day count as known. About 22 sessions share a day.
  BEAM         one date per batch of 60 to 200 messages, and old and new statement usually share it; questions carry no date.
  MemBench     error and correction stand in the same session.
               For these three the order of the source is written into the times, a minute apart (in_order).
  MINTEval     'N versions before the latest' becomes a date (as_of, dated_text).
  RUMBA        the question date is given; one session a day.
"""
from __future__ import annotations

import ast
import collections
import datetime as dt
import gzip
import hashlib
import http.client
import io
import json
import os
import re
import tarfile
import time
import urllib.request

HF = "https://huggingface.co/datasets/"
GH = "https://raw.githubusercontent.com/"
CL = "https://codeload.github.com/"

# name: (address, bytes, sha256, licence as stated by the source). None = not recorded, the value is only printed.
# Every address is pinned to a revision or commit. Sizes and SHA-256 of the Hugging Face files were read from its API on
# 2026-12-23; those of the GitHub files, of tkbc, PersonaMem, LifeBench and the two small MMEnterprise files were measured that day. GitHub builds its .tar.gz archives on demand, so
# their bytes can change; for them CONTENT holds a hash over the paths and the contents of the files that are used.
SOURCES = {
    "longmemeval_oracle": (HF + "xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_oracle.json",
                           15388478, "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c", "MIT"),
    "longmemeval_s": (HF + "xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json",
                      277383467, "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442", "MIT"),
    "longmemeval_m": (HF + "xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_m_cleaned.json",
                      2737100077, "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f", "MIT"),
    "validmem": (GH + "zhoushuo119-creator/MemFSM/4bf195721890f1a3d4e31a5631838963586cdb08/data/validmem/validmem.json",      # same Git blob as the
                 771395, "abb03ef867355f3fc47459b6ce508af05ae4aa2a6b06846c8feae368255558d0", "CC BY 4.0"),                      # file on Hugging Face
    "rumba_en": (HF + "ai-forever/RUMBA/resolve/d0480d86d4ef20701d8538dd3d50528ee065ab63/rumba-en.jsonl",
                 538820093, "909651a69ba4a2a9aec584371ebe7098126533e0f6c2ac552642b04cd465ac28", "MIT"),
    "minteval_wiki_revisions": (HF + "dinobby/MINTEval/resolve/9b9c5befc5126a4ca0fd88cc03c03260142a0883/data/wiki_revisions-00000-of-00001.parquet",
                                33938468, "21d49adc5c30d5685d8806e294be4acd549382a7ceeac9fc75c10396f0f5e54a", "CC BY 4.0"),
    "minteval_github_commits": (HF + "dinobby/MINTEval/resolve/9b9c5befc5126a4ca0fd88cc03c03260142a0883/data/github_commits-00000-of-00001.parquet",
                                21004299, "bce50e7479115a5dec1e2d9097b1c15a5da806581daf5fd1a9d492b705f154f6", "CC BY 4.0"),
    "minteval_multi_turn_dialogue": (HF + "dinobby/MINTEval/resolve/9b9c5befc5126a4ca0fd88cc03c03260142a0883/data/multi_turn_dialogue-00000-of-00001.parquet",
                                     84593503, "ad3aedd39bd51eecf7111f330a24588eaf802f3d7f2d287742d9bfe2fe6ef566", "CC BY 4.0"),
    "minteval_state_tracking": (HF + "dinobby/MINTEval/resolve/9b9c5befc5126a4ca0fd88cc03c03260142a0883/data/state_tracking-00000-of-00001.parquet",
                                66480, "88eba875ad17508dcbee50f9594b3777b436197c299d044f64c5047297f70077", "CC BY 4.0"),
    "halumem_long": (HF + "IAAR-Shanghai/HaluMem/resolve/cb04336aa1b732d4b24f5186c552456b4099806e/HaluMem-Long.jsonl",
                     106535674, "dfdbed570b402b7b8c17e0d7808fc6f3ae7a53b6144f18feb16bbdd3f55cb0c9", "CC BY-NC-ND 4.0"),
    "beam_10m_0": (HF + "Mohammadta/BEAM-10M/resolve/9b2096193fe74e2837e4713e483351e19817773c/data/10M-00000-of-00002.parquet",
                   153844664, "31d96fd47ec56221d202e68792f26c00e49467dd4b36ee105c36ebd19ef78ad5", "CC BY-SA 4.0"),
    "beam_10m_1": (HF + "Mohammadta/BEAM-10M/resolve/9b2096193fe74e2837e4713e483351e19817773c/data/10M-00001-of-00002.parquet",
                   189980875, "a4f13fe25af51d57405ae41008689c31d1421377f3efde56a024b441deb2ee65", "CC BY-SA 4.0"),
    "halumem_medium": (HF + "IAAR-Shanghai/HaluMem/resolve/cb04336aa1b732d4b24f5186c552456b4099806e/HaluMem-Medium.jsonl",
                       33511525, "486fbc130a5c8781a2af27ffa508a1d7855245137aa449c193ac4d29c45634e7", "CC BY-NC-ND 4.0"),
    "memora": (CL + "geniesinc/Memora/tar.gz/a6493188efc836d6511ed5e4163fe3ba87da30ff", None, None, "Apache-2.0"),
    "mmenterprise_questions": (HF + "MMEnterprise-Bench/MMEnterprise-Bench/resolve/fdda1021ebe79173c73b16231b9812cd907d056b/qa/rows.json",
                               2493935, "098beccf82b3e03faccbc6a099591f818a569fdde9d85cae84957c296b9238c8", "CC BY 4.0"),
    "mmenterprise_corpus": (HF + "MMEnterprise-Bench/MMEnterprise-Bench/resolve/fdda1021ebe79173c73b16231b9812cd907d056b/corpus/units.json",
                            3678952, "ba669ece6576132d0db7a8bd2debbd22c856243124a67bf158cdd158f3575411", "CC BY 4.0"),
    "mmenterprise_ranks_2b": (HF + "MMEnterprise-Bench/MMEnterprise-Bench/resolve/fdda1021ebe79173c73b16231b9812cd907d056b/retrieval/ranks_2b.json",
                              15620596, "7a24c3228edfab3d74d39f033bb9b40570af6271e68b7e2d998262c4f7b5e5e8", "CC BY 4.0"),
    "beam_100k": (HF + "Mohammadta/BEAM/resolve/3205395e897e7318c7b094ef4e6047b9b82dbb03/data/100K-00000-of-00001.parquet",
                  5429768, "c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace", "CC BY-SA 4.0"),
    "beam_500k": (HF + "Mohammadta/BEAM/resolve/3205395e897e7318c7b094ef4e6047b9b82dbb03/data/500K-00000-of-00001.parquet",
                  33956263, "af05921c979355038e1761b7cde3d2dd713200dd3071b278de0200f6c7f30122", "CC BY-SA 4.0"),
    "beam_1m": (HF + "Mohammadta/BEAM/resolve/3205395e897e7318c7b094ef4e6047b9b82dbb03/data/1M-00000-of-00001.parquet",
                66156374, "41b5acbbb55a586b1305514ef9d9fb03365d9b3331b598a1c2dd7603d93ef533", "CC BY-SA 4.0"),
    "stale": (HF + "STALEproj/STALE/resolve/617c51dc200b5ab09970834144c7e51c77959af0/T1_T2_400_FULL.json",
              305908212, "5f3ec375179e20e2e94469e018189188f34e2e7e5f21cbecbd99fcfa648c1876", "CC BY 4.0"),
    "mmenterprise_ranks_8b": (HF + "MMEnterprise-Bench/MMEnterprise-Bench/resolve/fdda1021ebe79173c73b16231b9812cd907d056b/retrieval/ranks_8b.json",
                              15671153, "bee2bf682a953ba68ce488c5324b781cf19740342f735422f916319aed60ea29", "CC BY 4.0"),
    "mab_conflict": (HF + "ai-hyz/MemoryAgentBench/resolve/7ea066982b140a19337e17e60d45d4076e042faf/data/Conflict_Resolution-00000-of-00001.parquet",
                     1491588, "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45", "MIT (card), CC BY 4.0 (paper)"),
    "locomo": (GH + "snap-research/locomo/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json", 2805274,
               "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4", "CC BY-NC 4.0"),
    "locomo_errors": (GH + "dial481/locomo-audit/ded8d0f08903d72b5a5eeda4fee5ced76126e7bc/errors.json", 150552,
                      "f298ef46263fada20688a1d672be37d4f488c6da3b19343eea55ae5c1b5fe55e", "CC BY-NC 4.0"),
    "membench_ku": (GH + "import-myself/Membench/7989435ac98ba2de0dededef74e4e02498db8baa/MemData/FirstAgent/knowledge_update.json", 69972511,
                    "ab4851ff4689777bd620895aa0080ba94f3c499c34be6b90df2c5bfbd006d074", "MIT (badge only, no licence file)"),
    "memops": (CL + "MemTensor/MemOps/tar.gz/312af65e2c7b6d1b70f062ffa8b4cde32aaf6f35", None, None, "MIT"),
    "tempreason_test_l2": (HF + "tonytan48/TempReason/resolve/1646dea364ac667dd6098646da7d6638de00cc71/test_l2.json",
                           67471020, "9292d14519e34441c43efda9a0739a27a498665039f0e2c354c3dcde709c9021", "CC BY-SA 3.0"),
    "tempreason_train_l2": (HF + "tonytan48/TempReason/resolve/1646dea364ac667dd6098646da7d6638de00cc71/train_l2.json",
                            165556775, "0a069791179f7b111039415e0e766f0c1ea40150fd96aea3bae0ecdb484be962", "CC BY-SA 3.0"),
    "tempreason_val_l2": (HF + "tonytan48/TempReason/resolve/1646dea364ac667dd6098646da7d6638de00cc71/val_l2.json",
                          58620501, "8363b6d74bbe57e05f22f4eccd045c366c647a205edf31cc0fccf4d234a72282", "CC BY-SA 3.0"),
    "wikifactdiff_legacy": (HF + "Orange/WikiFactDiff/resolve/bb17ffbff7b2d28e4cd12e251af3db50d7fa18ea/20210104-20230227_legacy/train.parquet",
                            177696222, "f570626179f1955b4e3fcbbd2bdf2eb3ecb9ef13c855d92fdeb02fbc9e0dec58", "CC BY-SA 4.0"),
    "tkbc": ("https://dl.fbaipublicfiles.com/tkbc/data.tar.gz", 76446428, "2a993856622981535067a5ba54a5c649e7b50bf6ba0cb2197c17b2e9c069d25e", "CC BY-NC (code repository facebookresearch/tkbc); facts from Wikidata"),
    "personamem_v2_text": (HF + "bowen-upenn/PersonaMem-v2/resolve/ed956dea41521fc4499acbc63f966e0fd3c053ba/benchmark/text/benchmark.csv",
                           42426457, "95f2a8a324aab7baf2af937feae12731369e2abf7cad5ab3e170594cb25a3e52", "CC BY 4.0"),
    "lifebench_en": (HF + "C1754955896/Lifebenchv2.0/resolve/3d06052d5ef2d94d9042bd2845787bfd37ba925d/locomo_format/lifebench_locomo_conversation_format_v2.0_3380QA_en.json",
                     30838559, "924729a99d469c3db94f90c861662989f8fe19538b2d65ef38b65b382bdf1157", "Apache-2.0"),
    "timeqa_dev": (GH + "wenhuchen/Time-Sensitive-QA/ca7a736d262889b77fe07d924957d02190295cf3/dataset/annotated_dev.json", 8889195,
                   "7d851056974c2af85abc2167a4416a8b376a3f4e84541af488b6197edd76a4f7", "BSD 3-Clause"),
    "timeqa_test": (GH + "wenhuchen/Time-Sensitive-QA/ca7a736d262889b77fe07d924957d02190295cf3/dataset/annotated_test.json", 8849256,
                    "848226a51b31ca71f888e48ee799f48e7490161fad551822285257bb8cc884dc", "BSD 3-Clause"),
    "timeqa_train": (GH + "wenhuchen/Time-Sensitive-QA/ca7a736d262889b77fe07d924957d02190295cf3/dataset/annotated_train.json", 40821820,
                     "390b3a488f275b5fde62c966d336fca4c2233654c7b7cc9f7d8f47769f32d4e8", "BSD 3-Clause"),
    "legislators_historical": (GH + "unitedstates/congress-legislators/e8dfb02567d57572de695f6b400740139d6deeb2/legislators-historical.json", 13485560,
                               "fe721d14f7a172b2b722a8c79d2420bfb5539af9e1e2b7afa5508d20a8a19797", "CC0 1.0"),
    "legislators_current": (GH + "unitedstates/congress-legislators/e8dfb02567d57572de695f6b400740139d6deeb2/legislators-current.json", 1469113,
                            "bb62b4e82121e58f5715bf5062f9c5838a854440ca2ac402955310379a77c74e", "CC0 1.0"),
    "endoflife": (CL + "endoflife-date/release-data/tar.gz/94b7feb2378cd369a7bb9ea51e867738f8f95b8c", None, None, "MIT"),
}

CONTENT = {"memora": (27644, "192502af5d8f14c88c94d4b6f1bd6744d07428ec7cc742b115818ec2692e594b"),
           "memops": (403, "a7554956cd432393c952780c570ade66e46ed5634cecd94c4aef743d914c6c94"),
           "endoflife": (432, "4376f2a592a30ab7fb717bbd418fc1bf95ed06e4c699542dedb1870e9128e84c")}
WANT = {"memora": lambda p: p.startswith("data/") and p.endswith(".json"),
        "memops": lambda p: p.startswith("generated_result/2-evidence_conversation/") and p.endswith(".json"),
        "endoflife": lambda p: p.startswith("releases/") and p.endswith(".json")}

# LongMemEval questions for which a wrong answer, an unclear answer or a wrong evidence label was reported in public
# (GitHub issues of xiaowu0162/LongMemEval up to 2026-12-23, read by the data step; reports, not verdicts of ours).
LME_REPORTED = {
    "370a8ff4": "answer", "dd2973ad": "answer", "618f13b2": "answer", "37f165cf": "answer", "9aaed6a3": "answer",
    "gpt4_f420262d": "answer", "gpt4_2f8be40d": "answer", "a2f3aa27": "answer", "7024f17c": "answer",
    "51a45a95": "evidence label", "eac54add": "evidence label", "gpt4_5dcc0aab": "evidence label", "46a3abf7": "evidence label",
}
LOCOMO_TYPES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


# ------------------------------------------------------------------------------------------------- download and checks
def fetch(name: str, cache: str | None = None, tries: int = 4, quiet: bool = False) -> bytes:
    """Bytes of a source. Stops with an error when size or SHA-256 (for GitHub archives: the hash over their contents) differ
    from the recorded values."""
    url, size, sha, lic = SOURCES[name]
    path = os.path.join(cache, name) if cache else None
    t0 = time.time()
    if path and os.path.exists(path):
        data = open(path, "rb").read()
    else:
        for k in range(tries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (research data loader)"})
                data = urllib.request.urlopen(req, timeout=600).read()
                break
            except Exception as e:                                              # noqa: BLE001 - retried, then raised
                if k == tries - 1:
                    raise RuntimeError(f"{name}: {url}: {e}") from e
                time.sleep(3 * 2 ** k)
        if path:
            os.makedirs(cache, exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
    got = hashlib.sha256(data).hexdigest()
    if not quiet:
        state = "not recorded" if sha is None else ("same as recorded" if got == sha else "DIFFERENT")
        print(f"{name}\n  url    {url}\n  bytes  {len(data)} (recorded {size})\n  sha256 {got} ({state})\n  licence {lic}\n  seconds {time.time() - t0:.1f}")
    if size is not None and len(data) != size:
        raise ValueError(f"{name}: {len(data)} bytes, expected {size}")
    if sha is not None and got != sha:
        raise ValueError(f"{name}: SHA-256 {got}, expected {sha}")
    if name in CONTENT:
        n, _ = content_hash(name, data)                                          # raises when the contents differ
        if not quiet:
            print(f"  content hash over {n} files: same as recorded")
    return data


def stream_records(name: str, block: int = 1 << 23, quiet: bool = False, url: str | None = None):
    """Yields the objects of a large file (a JSON list, or one object per line) one by one, so that never more than one block
    and one object are held. A broken connection is resumed at the same byte. Size and SHA-256 are known only at the end: use
    the results only if the generator ran to its end without an error."""
    import codecs
    addr, size, sha, lic = SOURCES[name]
    addr = url or addr
    h, n, t0, items, buf, stop, bad = hashlib.sha256(), 0, time.time(), 0, "", False, 0
    utf, dec, r = codecs.getincrementaldecoder("utf-8")(), json.JSONDecoder(), None
    while not stop:
        try:
            if r is None:
                req = urllib.request.Request(addr, headers={"User-Agent": "python-urllib (research data loader)", **({"Range": f"bytes={n}-"} if n else {})})
                r = urllib.request.urlopen(req, timeout=600)
                if n and r.status != 206:
                    raise RuntimeError("the server does not resume a download")
            b = r.read(block)
        except (OSError, http.client.HTTPException) as e:                        # a broken line, not a wrong file
            bad, r = bad + 1, None
            if bad > 8:
                raise RuntimeError(f"{name}: {addr}: {e}") from e
            time.sleep(min(60, 3 * 2 ** bad))
            continue
        if not b and size is not None and n < size and bad <= 8:                 # closed too early
            bad, r = bad + 1, None
            continue
        stop = not b
        h.update(b)
        n += len(b)
        buf += utf.decode(b, final=stop)
        pos = 0
        while True:
            while pos < len(buf) and buf[pos] in " \r\n\t,[]":
                pos += 1
            if pos == len(buf):
                break
            try:
                o, pos = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if stop:
                    raise
                break                                                            # the object goes on in the next block
            items += 1
            yield o
        buf = buf[pos:]
    got = h.hexdigest()
    if not quiet:
        state = "not recorded" if sha is None else ("same as recorded" if got == sha else "DIFFERENT")
        print(f"{name} (streamed)\n  url    {addr}\n  bytes  {n} (recorded {size})\n  sha256 {got} ({state})\n  licence {lic}\n  objects {items}, reconnections {bad}, seconds {time.time() - t0:.1f}")
    if (size is not None and n != size) or (sha is not None and got != sha):
        raise ValueError(f"{name}: {n} bytes with SHA-256 {got}, expected {size} and {sha}")


def read_parquet(data: bytes, columns: list[str] | None = None) -> list[dict]:
    """Rows of a parquet file as plain Python objects. For BEAM give columns=["conversation_id", "chat", "probing_questions"]: the
    other columns of the 10M part repeat the whole dialogue."""
    import pyarrow.parquet as pq
    return pq.read_table(io.BytesIO(data), columns=columns).to_pylist()


def tar_files(data: bytes, want):
    """Yields (path without the top folder, bytes) of the files of a .tar.gz for which want(path) is true."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf:
            p = m.name.split("/", 1)[-1]
            if m.isfile() and want(p):
                yield p, tf.extractfile(m).read()


def content_hash(name: str, data: bytes) -> tuple[int, str]:
    """Number of used files of an archive and SHA-256 over their sorted 'path<TAB>SHA-256' lines; checked when recorded."""
    L = sorted(f"{p}\t{hashlib.sha256(b).hexdigest()}" for p, b in tar_files(data, WANT[name]))
    h = hashlib.sha256("\n".join(L).encode()).hexdigest()
    if name in CONTENT and CONTENT[name] != (len(L), h):
        raise ValueError(f"{name}: content hash {(len(L), h)}, expected {CONTENT[name]}")
    return len(L), h


# ------------------------------------------------------------------------------------------------------- text helpers
_NUM = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
_NUM.update(twice="2", thrice="3", third="3", fourth="4", fifth="5", sixth="6")
_STOP = set("""a an the and or but if so as at by for from in into of on onto to up with without about over under again
further then than that this these those there here when where which who whom whose what why how all any both each few more
most other some such no nor not only own same too very can will just don should now i me my mine we our you your he him his
she her it its they them their is am are was were be been being have has had having do does did doing would could may might
must shall also really actually currently recently lately still already like get got getting going went go want need think
know way thing things much many lot lots one ones day days week weeks month months year years time times ago last next since
until during while before after new""".split())


def tokens(s: str) -> list[str]:
    s = re.sub(r"(\d),(\d)", r"\1\2", str(s).lower().replace("\u2019", "'"))
    return re.findall(r"\d+(?:[.:]\d+)*|[a-z]+", s)


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "ies", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def numbers(s: str) -> set[str]:
    """Numbers of a text, also written as words from two to twenty."""
    out = set()
    for t in tokens(s):
        if t[0].isdigit():
            out.add(t)
        elif t in _NUM and t not in ("one", "zero"):
            out.add(_NUM[t])
    return out


def content_words(s: str) -> set[str]:
    return {_stem(t) for t in tokens(s) if not t[0].isdigit() and t not in _STOP and t not in _NUM and len(t) > 2}


def _plain(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def gold_share(gold, text: str) -> float | None:
    """Share of the gold answer that a text holds: of its numbers if it has any, else of its content words."""
    a = str(gold)
    a = re.split(r"\(|\bor\b", a)[0] if len(a) > 12 else a
    n = numbers(a)
    if n:
        return len(n & numbers(text)) / len(n)
    w = content_words(a)
    return len(w & content_words(text)) / len(w) if w else None


def value_change_rule(gold, statements: list[str]) -> bool | None:
    """Rule H (used where a set has no update label). statements: the evidence texts, one per session, oldest first.

    True when the newest statement holds the whole gold answer, at least one older statement does not, and that older
    statement shares two or more content words with the newest one. None when fewer than two sessions hold evidence.
    Measured against the knowledge-update label of LongMemEval in measure_longmemeval()."""
    if len(statements) < 2:
        return None
    new = gold_share(gold, statements[-1])
    if new is None or new < 0.99:
        return False
    w = content_words(statements[-1])
    return any((gold_share(gold, s) or 0.0) < 0.99 and len(content_words(s) & w) >= 2 for s in statements[:-1])


# ------------------------------------------------------------------------------------------------------- LongMemEval
def _lme_time(s: str) -> dt.datetime:
    return dt.datetime.strptime(re.sub(r"\s*\([A-Za-z]+\)\s*", " ", s).strip(), "%Y/%m/%d %H:%M")


def parse_longmemeval(raw: list[dict]) -> dict:
    """LongMemEval oracle or S file. Sessions are sorted by time. In a knowledge-update question the evidence turns of the
    newest evidence session get the role 'current', older ones 'superseded' (a few questions ask for the older value: see
    ku_modes.json)."""
    dialogues, questions = [], []
    for x in raw:
        qid, ku = x["question_id"], x["question_type"] == "knowledge-update"
        order = sorted(range(len(x["haystack_sessions"])), key=lambda i: (_lme_time(x["haystack_dates"][i]), i))
        sess, ev = [], []
        for pos, i in enumerate(order):
            when = _lme_time(x["haystack_dates"][i])
            sid = f"{pos:03d}:{x['haystack_session_ids'][i]}"
            turns = []
            for j, m in enumerate(x["haystack_sessions"][i]):
                tid = f"{sid}#{j}"
                turns.append({"tid": tid, "speaker": m["role"], "text": m["content"]})
                if m.get("has_answer"):
                    ev.append((when, pos, tid))
            sess.append({"sid": sid, "when": when.isoformat(), "turns": turns})
        newest = max((e[1] for e in ev), default=None)
        q_at = _lme_time(x["question_date"])
        questions.append({
            "qid": qid, "did": qid, "cluster": qid, "qtype": x["question_type"], "text": x["question"],
            "gold": str(x["answer"]), "answerable": not qid.endswith("_abs"),
            "asked_at": q_at.replace(hour=23, minute=59, second=59).isoformat(), "stated_at": q_at.isoformat(),
            "evidence": [[t, "superseded" if ku and p != newest else "current"] for _, p, t in ev],
            "outdated_values": [], "flags": ([f"reported: {LME_REPORTED[qid]}"] if qid in LME_REPORTED else []),
            "answer_sessions": list(x["answer_session_ids"])})
        dialogues.append({"did": qid, "sessions": sess})
    return {"name": "longmemeval", "dialogues": dialogues, "questions": questions, "facts": []}


def iter_longmemeval(name: str = "longmemeval_m", evidence_only: bool = False):
    """The histories of a LongMemEval file one after the other, each as (dialogue, question). For the M file (2.7 GB, about
    5.5 MB per history). evidence_only keeps the text of the evidence turns only: enough for measure_longmemeval."""
    for x in stream_records(name):
        b = parse_longmemeval([x])
        d, q = b["dialogues"][0], b["questions"][0]
        if evidence_only:
            keep = {t for t, _ in q["evidence"]}
            q["sizes"] = {"sessions": len(d["sessions"]), "turns": sum(len(s["turns"]) for s in d["sessions"]),
                          "user_turns": sum(t["speaker"] == "user" for s in d["sessions"] for t in s["turns"]), "characters": sum(len(t["text"]) for s in d["sessions"] for t in s["turns"])}
            for s in d["sessions"]:
                s["turns"] = [t for t in s["turns"] if t["tid"] in keep]
        yield d, q


def in_order(b: dict, split: bool = False, step: int = 60) -> dict:
    """Makes the order of the source visible in the times. Sessions of one day that carry only a date, or the same time, get times a
    minute apart in the order of the source; dates and different times of the source stay. split=True cuts every session into its exchanges first (a user turn with
    the replies to it; session ids '007.012'), for sources where a statement and its replacement stand in one session. A turn's own
    time ('at') is used where the source gives one. Without this a filter by time cannot tell old from new inside a day:
    in BEAM 100K the two statements stand on the same day in all 39 labelled update questions."""
    D = []
    for d in b["dialogues"]:
        out, last, real = [], None, None                                          # last = given out, real = in the source
        for s in d["sessions"]:
            groups = [s["turns"]]
            if split:
                groups = []
                for t in s["turns"]:
                    if not groups or t["speaker"] == "user":
                        groups.append([])
                    groups[-1].append(t)
            for k, g in enumerate(groups):
                at = (g[0].get("at") if g else None) or s["when"]
                if at is None:
                    out.append({**s, "sid": f"{s['sid']}.{k:03d}" if split else s["sid"], "turns": g})
                    continue
                t = src = dt.datetime.fromisoformat(at)
                day_only = src.time() == dt.time(0)
                if last and t.date() == last.date() and t <= last and (day_only or src >= real):
                    t = last + dt.timedelta(seconds=step)                        # a source that steps back in time is left as it is
                last, real = t, src
                out.append({**s, "sid": f"{s['sid']}.{k:03d}" if split else s["sid"], "when": t.isoformat(), "turns": g})
        D.append({**d, "sessions": out})
    return {**b, "dialogues": D}


def _texts(b: dict) -> dict:
    return {t["tid"]: t["text"] for d in b["dialogues"] for s in d["sessions"] for t in s["turns"]}


def measure_longmemeval(b: dict) -> dict:
    """Counts per type, share of questions with a superseded evidence statement (label and rule H), and the date check."""
    out = collections.defaultdict(collections.Counter)
    gaps, hit = [], collections.Counter()
    for d, q in zip(b["dialogues"], b["questions"]):
        text = {t["tid"]: t["text"] for s in d["sessions"] for t in s["turns"]}
        when = {t["tid"]: s["when"] for s in d["sessions"] for t in s["turns"]}
        c = out[q["qtype"]]
        c["questions"] += 1
        c["abstention"] += not q["answerable"]
        ids = [s["sid"].split(":", 1)[1] for s in d["sessions"]]
        c["histories with a repeated session id"] += len(set(ids)) < len(ids)
        ev = collections.OrderedDict()
        for tid, role in q["evidence"]:
            ev.setdefault(tid.split("#")[0], []).append(tid)
        c["evidence in two or more sessions"] += len(ev) >= 2
        c["evidence dated after the stated minute"] += any(when[t] > q["stated_at"] for t, _ in q["evidence"])
        c["evidence dated after the end of the question day"] += any(when[t] > q["asked_at"] for t, _ in q["evidence"])
        c["history dated after the stated minute"] += any(s["when"] > q["stated_at"] for s in d["sessions"])
        lab = any(r == "superseded" for _, r in q["evidence"]) and q["answerable"]
        c["label: superseded evidence"] += lab
        h = value_change_rule(q["gold"], [" ".join(text[t] for t in v) for v in ev.values()]) if q["answerable"] else False
        c["rule H: superseded evidence"] += bool(h)
        if h is not None and q["answerable"]:
            hit["both" if h and lab else "rule only" if h else "label only" if lab else "neither"] += 1
        if lab:
            o = max(when[t] for t, r in q["evidence"] if r == "superseded")
            n = min(when[t] for t, r in q["evidence"] if r == "current")
            gaps.append((dt.datetime.fromisoformat(n) - dt.datetime.fromisoformat(o)).total_seconds() / 86400)
    tot = collections.Counter()
    for c in out.values():
        tot.update(c)
    n = tot["questions"]
    p, r = hit["both"] / max(1, hit["both"] + hit["rule only"]), hit["both"] / max(1, hit["both"] + hit["label only"])
    gaps.sort()
    return {"questions": n, "per_type": {k: dict(v) for k, v in out.items()}, "total": dict(tot),
            "share_label": round(tot["label: superseded evidence"] / n, 4),
            "share_rule_H": round(tot["rule H: superseded evidence"] / n, 4),
            "rule_H_against_label": {**dict(hit), "precision": round(p, 3), "recall": round(r, 3)},
            "days_between_old_and_new_statement": {"median": round(gaps[len(gaps) // 2], 1), "max": round(gaps[-1], 1)} if gaps else None}


# ------------------------------------------------------------------------------------------------------------ LoCoMo
def parse_locomo(raw: list[dict], errors: list[dict] | None = None) -> dict:
    """LoCoMo (10 dialogues). Images enter as their caption text. errors: errors.json of dial481/locomo-audit."""
    flag = {e["question_id"]: e for e in (errors or [])}
    dialogues, questions = [], []
    for ci, c in enumerate(raw):
        conv, sess, tids = c["conversation"], [], set()
        nums = sorted(int(k.split("_")[1]) for k in conv if re.fullmatch(r"session_\d+", k))
        for k in nums:
            when = dt.datetime.strptime(conv[f"session_{k}_date_time"], "%I:%M %p on %d %B, %Y")
            turns = []
            for m in conv[f"session_{k}"]:
                cap = f" [shares an image: {m['blip_caption']}]" if m.get("blip_caption") else ""
                turns.append({"tid": m["dia_id"], "speaker": m["speaker"], "text": m["text"] + cap})
                tids.add(m["dia_id"])
            sess.append({"sid": f"D{k}", "when": when.isoformat(), "turns": turns})
        end = dt.datetime.fromisoformat(max(s["when"] for s in sess)).replace(hour=23, minute=59, second=59).isoformat()
        for qi, q in enumerate(c["qa"]):
            ids = []
            for e in q.get("evidence") or []:                       # repairs forms such as "D8:6; D9:17" and "D30:05"
                ids += [f"D{int(a)}:{int(b_)}" for a, b_ in re.findall(r"D:?(\d+):(\d+)", str(e))]
            ids = [i for i in dict.fromkeys(ids) if i in tids]
            e = flag.get(f"locomo_{ci}_qa{qi}")
            questions.append({
                "qid": f"{c['sample_id']}_q{qi}", "did": c["sample_id"], "cluster": c["sample_id"],
                "qtype": LOCOMO_TYPES[q["category"]], "text": q["question"],
                "gold": str(q.get("answer", q.get("adversarial_answer", ""))), "answerable": q["category"] != 5,
                "asked_at": end, "evidence": [[i, "current"] for i in ids], "outdated_values": [],
                "flags": [f"audit: {e['error_type']}"] if e else []})
        dialogues.append({"did": c["sample_id"], "sessions": sess})
    return {"name": "locomo", "dialogues": dialogues, "questions": questions, "facts": []}


def measure_locomo(b: dict) -> dict:
    text, out = _texts(b), collections.defaultdict(collections.Counter)
    for q in b["questions"]:
        c = out[q["qtype"]]
        c["questions"] += 1
        c["without usable evidence"] += not q["evidence"]
        c["flagged by the audit"] += bool(q["flags"])
        c["flagged: answer wrong or unclear"] += any("WRONG_CITATION" not in f for f in q["flags"])
        ev = collections.OrderedDict()
        for tid, _ in sorted(q["evidence"], key=lambda e: tuple(map(int, e[0][1:].split(":")))):
            ev.setdefault(tid.split(":")[0], []).append(text[tid])
        c["evidence in two or more sessions"] += len(ev) >= 2
        c["rule H: superseded evidence"] += bool(q["answerable"] and value_change_rule(q["gold"], [" ".join(v) for v in ev.values()]))
    tot = collections.Counter()
    for c in out.values():
        tot.update(c)
    return {"questions": tot["questions"], "per_type": {k: dict(v) for k, v in out.items()}, "total": dict(tot),
            "share_label": None, "share_rule_H": round(tot["rule H: superseded evidence"] / tot["questions"], 4)}


# ----------------------------------------------------------------------------------------------------------- HaluMem
_HALU_FORMATS = ("%b %d, %Y, %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%b %d, %Y, %H:%M", "%b %d, %Y")


def _halu_time(s) -> dt.datetime | None:
    s = str(s or "").strip()
    for f in _HALU_FORMATS:
        try:
            return dt.datetime.strptime(s, f)
        except ValueError:
            pass
    try:
        return dt.datetime.fromisoformat(s)
    except ValueError:
        return None


def parse_halumem(lines, min_jaccard: float | None = None) -> dict:
    """HaluMem JSONL. Every memory point is a fact. An update (is_update "True") closes the facts named in original_memories
    at its own time. The source has no turn ids: evidence holds the sessions in which the facts were stated (roles current, superseded,
    future), evidence_facts the facts themselves. The names are matched by their normalised text among the facts of earlier sessions of the same user; with
    min_jaccard also by the largest share of common content words, if it reaches that value."""
    dialogues, questions, facts = [], [], []
    for line in lines:
        if not line.strip():
            continue
        u = json.loads(line)
        did, sess, seen, earlier = u["uuid"], [], collections.defaultdict(list), []
        for i, s in enumerate(u["sessions"]):
            start, end = _halu_time(s.get("start_time")), _halu_time(s.get("end_time"))
            end = end or start
            sid = f"{i:03d}"
            sess.append({"sid": sid, "when": start.isoformat() if start else None,
                         "turns": [{"tid": f"{sid}#{j}", "speaker": t["role"], "text": t["content"]} for j, t in enumerate(s["dialogue"])]})
            for mi, m in enumerate(s.get("memory_points") or []):
                at = _halu_time(m.get("timestamp")) or end
                f = {"fid": f"{did}:{sid}.{mi}", "did": did, "key": m.get("memory_type"), "value": m["memory_content"],
                     "valid_from": at.isoformat() if at else None, "valid_to": None, "known_from": end.isoformat() if end else None,
                     "closed_by": None, "status": m.get("memory_source"), "session": i,
                     "is_update": str(m.get("is_update")).strip().lower() == "true",
                     "names_old": len(m.get("original_memories") or []), "old_found": 0, "old": []}
                if f["is_update"]:
                    for old in m.get("original_memories") or []:
                        cand = seen.get(_plain(old), [])
                        if not cand and min_jaccard is not None:
                            w = content_words(old) | numbers(old)
                            sim, o = max(((len(w & x["_w"]) / max(1, len(w | x["_w"])), k, x) for k, x in enumerate(earlier) if x["session"] < i), default=(0.0, 0, None))[::2]
                            cand = [o] if o is not None and sim >= min_jaccard else []
                        for o in cand:
                            f["old_found"] += 1
                            f["old"].append(o["fid"])
                            if o["valid_to"] is None:
                                o["valid_to"], o["closed_by"] = f["valid_from"], f["fid"]
                                o["closed_in_session"] = i
                            break
                facts.append(f)
                f["_w"] = (content_words(f["value"]) | numbers(f["value"])) if min_jaccard is not None else None
                earlier.append(f)
                seen[_plain(f["value"])].insert(0, f)                 # newest first
            for k, q in enumerate(s.get("questions") or []):
                ev = []
                for e in q.get("evidence") or []:
                    o = seen.get(_plain(e.get("memory_content")), [])
                    if o:
                        ev.append(o[0]["fid"])
                questions.append({
                    "qid": f"{did}:{sid}.q{k}", "did": did, "cluster": did, "qtype": q["question_type"], "text": q["question"],
                    "gold": str(q["answer"]), "answerable": q["question_type"] != "Memory Boundary",
                    "asked_at": end.isoformat() if end else None, "session": i, "evidence": [[f_, "current"] for f_ in ev],
                    "evidence_named": len(q.get("evidence") or []), "outdated_values": [], "future_values": [], "flags": [], "difficulty": q.get("difficulty")})
        dialogues.append({"did": did, "sessions": sess})
    by = {f["fid"]: f for f in facts}
    for f in facts:
        f.pop("_w", None)
    for q in questions:                                               # versions before and after the evidence fact
        roles = {}
        for i, _ in q["evidence"]:
            f = by[i]
            roles.setdefault(f"{f['session']:03d}", "current")
            todo = list(f["old"])
            while todo:
                o = by[todo.pop()]
                q["outdated_values"].append(o["value"])
                roles.setdefault(f"{o['session']:03d}", "superseded")
                todo += o["old"]
            if f["closed_by"] and f.get("closed_in_session", -1) > q["session"]:
                n = by[f["closed_by"]]
                q["future_values"].append(n["value"])
                roles.setdefault(f"{n['session']:03d}", "future")
        q["evidence_facts"], q["evidence"] = q["evidence"], [[k, v] for k, v in roles.items()]
    return {"name": "halumem", "dialogues": dialogues, "questions": questions, "facts": facts}


def measure_halumem(b: dict) -> dict:
    """Two shares per question type. before: an evidence fact is itself an update, so an older version of it was in the
    dialogue when the question was asked. after: an evidence fact is replaced in a later session, so the same question
    asked at the end has another answer unless the time of the question is respected."""
    F = {f["fid"]: f for f in b["facts"]}
    out = collections.defaultdict(collections.Counter)
    for q in b["questions"]:
        c = out[q["qtype"]]
        c["questions"] += 1
        c["evidence named"] += q["evidence_named"] > 0
        c["evidence found among the facts"] += bool(q["evidence_facts"])
        ev = [F[i] for i, _ in q["evidence_facts"]]
        c["before: older version of the evidence exists"] += any(f["is_update"] and f["names_old"] for f in ev)
        c["after: evidence replaced later"] += any(f["valid_to"] and f.get("closed_in_session", -1) > q["session"] for f in ev)
        c["evidence already replaced when asked"] += any(f["valid_to"] and f.get("closed_in_session", 10 ** 9) <= q["session"] for f in ev)
    tot = collections.Counter()
    for c in out.values():
        tot.update(c)
    up = [f for f in b["facts"] if f["is_update"]]
    depth = {}
    for f in b["facts"]:                                            # facts are in time order
        depth[f["fid"]] = 1 + max((depth[o] for o in f["old"]), default=0)
    n = tot["questions"]
    sizes = [len(d["sessions"]) for d in b["dialogues"]]
    return {"users": len(b["dialogues"]), "sessions": sum(sizes), "turns": sum(len(s["turns"]) for d in b["dialogues"] for s in d["sessions"]),
            "sessions_without_time": sum(s["when"] is None for d in b["dialogues"] for s in d["sessions"]),
            "facts": len(b["facts"]), "facts_by_type": dict(collections.Counter(f["key"] for f in b["facts"])),
            "facts_by_source": dict(collections.Counter(f["status"] for f in b["facts"])),
            "updates": len(up), "updates_naming_an_old_fact": sum(f["names_old"] > 0 for f in up),
            "old_facts_named": sum(f["names_old"] for f in up), "old_facts_found_by_text": sum(f["old_found"] for f in up),
            "facts_with_closed_interval": sum(f["valid_to"] is not None for f in b["facts"]),
            "chain_length_counts": dict(collections.Counter(depth.values())),
            "questions": n, "per_type": {k: dict(v) for k, v in out.items()}, "total": dict(tot),
            "share_label": round(tot["before: older version of the evidence exists"] / n, 4),
            "share_replaced_later": round(tot["after: evidence replaced later"] / n, 4)}


def halumem_matching(lines, show: int = 14) -> dict:
    """How the texts in original_memories relate to the memory points of the same user, and whether sessions are in time order.
    For every named old fact: the same words in an earlier session, in the same or a later session, in the persona text, or else
    the earlier fact with the largest share of common content words (Jaccard)."""
    c, best, examples, inv = collections.Counter(), [], [], collections.Counter()
    for line in lines:
        if not line.strip():
            continue
        u = json.loads(line)
        P = _plain(json.dumps(u.get("persona_info"), ensure_ascii=False))
        T = [_halu_time(s.get("start_time")) for s in u["sessions"]]
        inv["sessions"] += len(T)
        back = [(a - b).days for a, b in zip(T, T[1:]) if b < a]
        inv["steps back in time"] += len(back)
        inv["users with a step back"] += bool(back)
        inv["largest step back in days"] = max([inv["largest step back in days"]] + back)
        pts = [(i, _plain(m["memory_content"]), content_words(m["memory_content"]) | numbers(m["memory_content"]), m) for i, s in enumerate(u["sessions"])
               for m in s.get("memory_points") or []]
        first = {}
        for i, t, _, _ in pts:
            first.setdefault(t, i)
        for i, t, _, m in pts:
            if str(m.get("is_update")).lower() != "true":
                continue
            c["updates"] += 1
            for old in m.get("original_memories") or []:
                o = _plain(old)
                c["old facts named"] += 1
                if first.get(o, 10 ** 9) < i:
                    c["same text in an earlier session"] += 1
                    continue
                if o in first:
                    c["same text in the same or a later session"] += 1
                    continue
                if o and o in P:
                    c["text stands in the persona description"] += 1
                w = content_words(old) | numbers(old)
                sim, k = max(((len(w & x) / max(1, len(w | x)), j) for j, (a, _, x, _) in enumerate(pts) if a < i), default=(0.0, None))
                best.append(sim)
                if len(examples) < show:
                    examples.append({"old": old[:160], "closest_earlier_fact": pts[k][3]["memory_content"][:160] if k is not None else None, "jaccard": round(sim, 2), "new": m["memory_content"][:160]})
    best.sort()
    q = lambda p: round(best[int(p * (len(best) - 1))], 2) if best else None
    return {"counts": dict(c), "time_order": dict(inv), "no_equal_text": len(best), "jaccard_quartiles": [q(.25), q(.5), q(.75)],
            "jaccard_at_least": {str(t): sum(b >= t for b in best) for t in (0.5, 0.6, 0.7, 0.8, 0.9)}, "examples": examples}


# ------------------------------------------------------------------------------------------------------------ Memora
def _as_key(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False) if isinstance(x, (dict, list)) else str(x)


def memora_facts(did: str, sessions: list[dict]) -> tuple[list[dict], collections.Counter]:
    """Validity intervals from the operation log. A fact opens on the day of its 'add' (or of the update that brings it) and
    closes on the day of the 'delete' or 'update' that ends it. Expenses and daily steps are events, not states: they never
    close and are left out. log counts operations that found nothing to close."""
    facts, live, log = [], {}, collections.Counter()

    def opn(key, value, s):
        f = {"fid": f"{did}:{s['session_id']}", "did": did, "key": key, "value": value, "valid_from": s["date"], "valid_to": None,
             "known_from": s["date"], "closed_by": None, "status": "state", "from_session": s["session_id"], "to_session": None}
        facts.append(f)
        live[key] = f

    def cls(key, s, what):
        f = live.pop(key, None)
        if f is None:
            log[f"{what}: nothing open"] += 1
            return
        f["valid_to"], f["closed_by"], f["to_session"] = s["date"], f"{did}:{s['session_id']}", s["session_id"]
        log[f"{what}: closed"] += 1

    for s in sorted(sessions, key=lambda s: s["session_id"]):
        op, d, t = s["operation"], s["operation_details"] or {}, s["session_type"]
        if not op:
            continue
        if t == "goal":
            key = f"goal/{d['subcategory']}"
            if key in live:
                cls(key, s, "goal update")
            opn(key, d["item"], s)
        elif t == "preference":
            key = f"preference/{d['subcategory']}/{_as_key(d['item'])}"
            if op == "update" and d.get("update_type") == "value_update":
                cls(f"preference/{d['subcategory']}/{_as_key(d['old_item'])}", s, "preference value update")
            if op == "delete":
                cls(key, s, "preference delete")
            else:
                if key in live:
                    cls(key, s, "preference restated or changed")
                opn(key, d["preference"], s)
        elif d.get("category") in ("food_expenses", "step_tracker"):
            log["event, not a state"] += 1
        else:
            it = d["item"]
            if isinstance(it, dict):
                key = f"{d['category']}/{it.get('description') or it.get('event_name')}"
                val = it.get("date") or it.get("description") or it.get("event_name")
            else:
                key, val = f"document/{it}", "version of session %s" % s["session_id"]
            if op == "delete" and isinstance(it, dict):
                cls(key, s, f"{d['category']} delete")
            else:                                                     # a document changes with each operation, also with 'delete'
                if key in live:
                    cls(key, s, "document or event changed")
                opn(key, val, s)
    return facts, log


def _memora_states(s: dict, value, field: str | None) -> bool:
    """Does this session's operation state the given item as valid?"""
    d, op = s["operation_details"] or {}, s["operation"]
    it = d.get("item")
    if field:                                                                    # one field of a document, any operation shows its new state
        v = (d.get("content_data") or {}).get(field)
        return v == value or (isinstance(v, list) and value in v)
    if op not in ("add", "update"):
        return False
    if isinstance(it, dict):
        return value in (it.get("description"), it.get("event_name"))
    return it == value


def parse_memora(data: bytes, periods=("weekly", "monthly", "quarterly")) -> dict:
    """The repository archive of geniesinc/Memora. One dialogue per (period, persona). The source dates a session by day only; the
    sessions of one day get times a minute apart in the order of their numbers (see in_order).
    Evidence is given as the marked turns (share_memory). The source's list of forgotten items names the session that ENDED an item
    (a deletion or a replacement), not the one that stated it. So here: superseded = every earlier turn that states the item,
    ended_by = the turns that end it. A turn can have both roles: it then states one thing that still holds and one that does not
    (documents). 63 entries of the source name no item and are left out."""
    raw, qs = collections.defaultdict(list), {}
    for p, blob in tar_files(data, lambda p: p.startswith("data/") and p.endswith(".json") and p.split("/")[1] in periods):
        part = p.split("/")
        if len(part) == 5 and part[3] == "conversations":
            raw[f"{part[1]}/{part[2]}"].append(json.loads(blob))
        elif len(part) == 4 and part[3].startswith("evaluation_questions"):
            qs[f"{part[1]}/{part[2]}"] = json.loads(blob)
    dialogues, questions, facts, log = [], [], [], collections.Counter()
    for did in sorted(raw):
        S = sorted(raw[did], key=lambda s: s["session_id"])
        dialogues.append({"did": did, "sessions": [
            {"sid": str(s["session_id"]), "when": s["date"], "type": s["session_type"], "operation": s["operation"],
             "turns": [{"tid": f"{s['session_id']}#{t['turn']}", "speaker": t["speaker"], "text": t["message"],
                        "shares_memory": bool(t.get("share_memory"))} for t in s["conversation"]]} for s in S]})
        f, lg = memora_facts(did, S)
        facts += f
        log.update(lg)
        marked = {s["session_id"]: [f"{s['session_id']}#{t['turn']}" for t in s["conversation"] if t.get("share_memory")] or [str(s["session_id"])] for s in S}
        for task, L in (qs.get(did) or {"questions": {}})["questions"].items():
            for q in L:
                old = [o for o in (q.get("forgetting_evidence") or {}).get("forgotten_items") or [] if o.get("value") is not None]
                stated, lost = set(), 0
                for o in old:
                    doc = (next(s for s in S if s["session_id"] == o["session_id"])["operation_details"] or {}).get("item") if o.get("field") else None
                    hit = [s["session_id"] for s in S if s["session_id"] < o["session_id"] and s["operation"]
                           and (doc is None or (s["operation_details"] or {}).get("item") == doc) and _memora_states(s, o["value"], o.get("field"))]
                    stated.update(hit)
                    lost += not hit
                sub = q["evaluation"]["evaluation_questions"]
                cur = sorted({int(i) for i in _session_ids(q.get("memory_evidence"))})
                questions.append({
                    "qid": f"{did}/{q['question_id']}", "did": did, "cluster": did.split("/")[1], "qtype": task, "text": q["question"],
                    "gold": "", "answerable": True, "asked_at": q["question_date"] + "T23:59:59",
                    "evidence": [[t, "current"] for i in cur for t in marked[i]] + [[t, "superseded"] for i in sorted(stated) for t in marked[i]],
                    "ended_by": [t for i in sorted({o["session_id"] for o in old}) for t in marked[i]], "outdated_values": [o["value"] for o in old],
                    "flags": ([f"{lost} outdated items without an earlier statement"] if lost else []) + (["the source names no evidence"] if not cur else [])
                             + (["one turn states a valid and an outdated item"] if set(cur) & stated else []),
                    "rubric": sub, "future_values": [],
                    "checks_present": [e["evaluation_question"] for e in sub if e["evaluation_type"] == "memory_presence"],
                    "checks_absent": [e["evaluation_question"] for e in sub if e["evaluation_type"] == "forgetting_absence"]})
    return in_order({"name": "memora", "dialogues": dialogues, "questions": questions, "facts": facts, "log": dict(log)})


GOAL_NAMES = {"daily_steps": "daily step goal", "lunch": "weekly limit for lunch spending", "dinner": "weekly limit for dinner spending", "breakfast": "weekly limit for breakfast spending",
              "coffee": "weekly limit for coffee spending", "grocery": "weekly limit for grocery spending"}


def memora_asof_questions(b: dict, mode: str = "look back") -> list[dict]:
    """Point-in-time questions with exact answers, made from the operation log of Memora (Apache-2.0, so they may be published).
    A goal (daily steps, five spending limits) has one value at a time, and each value is said in exactly one marked turn. For every
    interval of a series with two or more different values one question asks for the value on a day inside the interval (never its
    first day). A number match scores the answer.
      "look back"   asked at the end of the dialogue, the date stands in the question. Later statements are listed in later_statements
      "asked then"  asked on that day without a date in the text; later statements have the role future
    In both modes outdated_values held before the day and future_values began to hold after it."""
    if mode not in ("look back", "asked then"):
        raise ValueError(mode)
    D = {d["did"]: d for d in b["dialogues"]}
    series = collections.defaultdict(list)
    for f in b["facts"]:
        if f["key"].startswith("goal/"):
            series[(f["did"], f["key"])].append(f)
    out = []
    for (did, key), F in sorted(series.items()):
        if len({f["value"] for f in F}) < 2:
            continue
        end = max(s["when"] for s in D[did]["sessions"])[:10]
        turn = {}
        for s in D[did]["sessions"]:
            for t in s["turns"]:
                if t["shares_memory"]:
                    turn.setdefault(s["sid"], t["tid"])
        name = GOAL_NAMES[key.split("/")[1]]
        for i, f in enumerate(F):
            a, z = dt.date.fromisoformat(f["valid_from"]), dt.date.fromisoformat(f["valid_to"] or end) + dt.timedelta(days=0 if f["valid_to"] else 1)
            if (z - a).days < 2:
                continue                                                     # no day that lies inside
            day = a + dt.timedelta(days=max(1, (z - a).days // 2))
            then = mode == "asked then"
            tid = [turn[str(x["from_session"])] for x in F]
            vals = lambda ks: sorted({F[k]["value"] for k in ks} - {f["value"]})
            out.append({"qid": f"{did}/{'then' if then else 'asof'}/{key.split('/')[1]}/{i}", "did": did, "cluster": did.split("/")[1],
                        "qtype": "as-of, current" if f["valid_to"] is None else "as-of, past",
                        "text": f"What is my {name}?" if then else f"What was my {name} on {day.day} {day:%B %Y}?",
                        "gold": str(f["value"]), "gold_aliases": [f"{f['value']:,}"], "answerable": True, "as_of": day.isoformat(),
                        "asked_at": (day.isoformat() if then else end) + "T23:59:59",
                        "evidence": [[tid[i], "current"]] + [[tid[k], "superseded"] for k in range(i)] + [[tid[k], "future"] for k in range(i + 1, len(F)) if then],
                        "later_statements": [tid[k] for k in range(i + 1, len(F))],
                        "outdated_values": [str(x) for x in vals(range(i))], "future_values": [str(x) for x in vals(range(i + 1, len(F)))], "flags": []})
    return out


def _session_ids(o) -> list[int]:
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "session_id" and isinstance(v, int):
                out.append(v)
            elif k == "session_history" and isinstance(v, list):                 # Memora documents: a plain list of session numbers
                out += [i for i in v if isinstance(i, int)]
            else:
                out += _session_ids(v)
    elif isinstance(o, list):
        for v in o:
            out += _session_ids(v)
    return out


def measure_memora(b: dict) -> dict:
    out = collections.defaultdict(collections.Counter)
    for q in b["questions"]:
        c = out[f"{q['did'].split('/')[0]} {q['qtype']}"]
        c["questions"] += 1
        c["superseded or deleted evidence"] += bool(q["checks_absent"])
        c["checks: must be present"] += len(q["checks_present"])
        c["checks: must be absent"] += len(q["checks_absent"])
    tot = collections.Counter()
    for c in out.values():
        tot.update(c)
    f = b["facts"]
    days = sorted((dt.date.fromisoformat(x["valid_to"]) - dt.date.fromisoformat(x["valid_from"])).days for x in f if x["valid_to"])
    kinds = collections.Counter()
    for x in f:
        kinds[x["key"].split("/")[0]] += 1
        kinds[x["key"].split("/")[0] + ", closed"] += x["valid_to"] is not None
    n = tot["questions"]
    return {"dialogues": len(b["dialogues"]), "sessions": sum(len(d["sessions"]) for d in b["dialogues"]),
            "turns": sum(len(s["turns"]) for d in b["dialogues"] for s in d["sessions"]),
            "operations": dict(collections.Counter(s["operation"] or "none" for d in b["dialogues"] for s in d["sessions"])),
            "facts": len(f), "facts_with_closed_interval": sum(x["valid_to"] is not None for x in f), "facts_by_kind": dict(kinds),
            "days_until_closed": {"median": days[len(days) // 2], "max": days[-1]} if days else None, "operation_log": b.get("log"),
            "questions": n, "per_type": {k: dict(v) for k, v in out.items()}, "total": dict(tot),
            "share_label": round(tot["superseded or deleted evidence"] / n, 4),
            "share_of_checks_on_outdated": round(tot["checks: must be absent"] / max(1, tot["checks: must be absent"] + tot["checks: must be present"]), 4)}


# ------------------------------------------------------------------------------------------- MMEnterprise-Bench (text)
def parse_mmenterprise(rows: list[dict], units: list[dict]) -> dict:
    """Workspace records. record_id 'p11::T:AR-00@2026-08-26T07:00' = version of record p11::T:AR-00 saved at that time. A version
    is valid until the next version of the same record. asked_at is the question field t. One dialogue per project, one session per
    record. Evidence named by the source is current, even if it is an old version (some questions ask for it: replaced_evidence);
    other versions of the same records are superseded, or future if saved after the question."""
    ver = collections.defaultdict(set)
    for u in units:
        if "@" in u["record_id"]:
            base, at = u["record_id"].rsplit("@", 1)
            ver[base].add(at)
    facts = []
    for u in units:
        base, at = (u["record_id"].rsplit("@", 1) + [None])[:2] if "@" in u["record_id"] else (u["record_id"], None)
        later = sorted(v for v in ver.get(base, ()) if at and v > at)
        facts.append({"fid": u["id"], "did": u["record_id"].split("::")[0], "key": base, "value": u["text"], "valid_from": u["timestamp"],
                      "valid_to": later[0] if later else None, "known_from": u["timestamp"], "closed_by": f"{base}@{later[0]}" if later else None,
                      "status": "image" if u.get("image") else "text", "record_id": u["record_id"]})
    by_rec, by_key, F = collections.defaultdict(list), collections.defaultdict(list), {f["fid"]: f for f in facts}
    proj = collections.defaultdict(list)
    for f in sorted(facts, key=lambda f: (f["valid_from"], f["fid"])):
        by_rec[f["record_id"]].append(f["fid"])
        by_key[f["key"]].append(f)
        proj[f["did"]].append({"sid": "s" + f["fid"], "when": f["valid_from"], "turns": [{"tid": f["fid"], "speaker": "record", "text": f["value"] or ""}]})
    questions = []
    for q in rows:
        ids = q.get("frozen_representative_retrieval_units") or [i for r in q.get("evidence") or [] for i in by_rec.get(r, [])]
        own = [i for i in ids if i in F]
        other = [f for k in {F[i]["key"] for i in own} for f in by_key[k] if f["fid"] not in own]
        role = [[f["fid"], "superseded" if f["valid_to"] and f["valid_to"] <= q["t"] else "future"] for f in other if f["valid_from"] > q["t"] or (f["valid_to"] and f["valid_to"] <= q["t"])]
        questions.append({"qid": q["id"], "did": q["project"], "cluster": q["project"], "qtype": q["task"], "text": q["q"],
                          "gold": str((q.get("gold") or {}).get("answer")), "answerable": q["answer_status"] == "answerable",
                          "asked_at": q["t"], "evidence": [[i, "current"] for i in ids] + role, "outdated_values": [], "flags": [],
                          "replaced_evidence": [i for i in own if F[i]["valid_to"] and F[i]["valid_to"] <= q["t"]],
                          "modality": q.get("evidence_modality"), "primary_task": q.get("primary_task")})
    return {"name": "mmenterprise", "dialogues": [{"did": k, "sessions": v} for k, v in proj.items()], "questions": questions, "facts": facts}


def measure_mmenterprise(b: dict, ranks: dict | None = None, ks=(10, 50)) -> dict:
    F = {f["fid"]: f for f in b["facts"]}
    hits = (ranks or {}).get("hits") or {}
    out = collections.defaultdict(collections.Counter)
    for q in b["questions"]:
        c = out[q["qtype"]]
        c["questions"] += 1
        c["text evidence only"] += q["modality"] == "text"
        ev = [F[i] for i, r in q["evidence"] if i in F and r == "current"]
        c["another, replaced version of an evidence record exists"] += any(r == "superseded" for _, r in q["evidence"])
        c["evidence holds a replaced version"] += any(f["valid_to"] and f["valid_to"] <= q["asked_at"] for f in ev)
        c["evidence later than the question"] += any(f["valid_from"] > q["asked_at"] for f in ev)
        if q["qid"] in hits:
            for k in ks:
                top = [F[h["id"]] for h in hits[q["qid"]][:k] if h["id"] in F]
                own = [f for f in top if f["did"] == q["did"]]                  # the ranking runs over all projects
                c[f"published top {k}, own project: a replaced version"] += any(f["valid_to"] and f["valid_to"] <= q["asked_at"] for f in own)
                c[f"published top {k}, own project: a record later than the question"] += any(f["valid_from"] > q["asked_at"] for f in own)
                c[f"published top {k}: records of other projects"] += len(top) - len(own)
                c[f"published top {k}: a replaced version"] += any(f["valid_to"] and f["valid_to"] <= q["asked_at"] for f in top)
                c[f"published top {k}: a record later than the question"] += any(f["valid_from"] > q["asked_at"] for f in top)
    tot = collections.Counter()
    for c in out.values():
        tot.update(c)
    n = tot["questions"]
    vers = collections.Counter(f["key"] for f in b["facts"] if "@" in f["record_id"])
    return {"records": len(b["facts"]), "text_records": sum(f["status"] == "text" for f in b["facts"]),
            "records_with_two_or_more_versions": sum(v >= 2 for v in vers.values()),
            "replaced_versions": sum(f["valid_to"] is not None for f in b["facts"]), "questions": n,
            "per_type": {k: dict(v) for k, v in out.items()}, "total": dict(tot),
            "share_label": round(tot["evidence holds a replaced version"] / n, 4),
            "share_top10_with_replaced_version": round(tot["published top 10: a replaced version"] / n, 4) if hits else None}


# -------------------------------------------------------------------------------------------------------------- BEAM
def _beam_time(s) -> dt.datetime | None:
    for f in ("%B-%d-%Y", "%B %d, %Y"):
        try:
            return dt.datetime.strptime(str(s).strip(), f)
        except ValueError:
            pass
    return None


def _messages(o, out):
    if isinstance(o, dict) and "role" in o and "content" in o:
        out.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            _messages(v, out)
    elif isinstance(o, list):
        for v in o:
            _messages(v, out)


def _beam_batches(chat):
    """The batches of a conversation. In the 10M part the chat is a list of plans ({'plan-3': [batch, ...]}, other plans empty)."""
    for b in chat:
        if isinstance(b, dict) and b and all(str(k).startswith("plan-") for k in b):
            for plan in b.values():
                yield from plan or []
        else:
            yield b


def parse_beam(rows: list[dict], tier: str) -> dict:
    """Rows of the parquet files, or dicts {conversation_id, chat, probing_questions} built from the GitHub folders. The date of
    a batch stands at its first message (time_anchor). Old and new message ids of an update are given by the source. The questions
    carry no date: they count as asked at the end of the last batch's day. A batch has one date for about 60 to 200 messages, so the
    sessions of the result are its exchanges, a minute apart (dates from the source, minutes ours; see in_order). In four
    dialogues of the 1M part the last batch starts again at message id 0: the second message gets the id '17~2', and where evidence
    names such an id, the message with more words of question and answer is taken and the question is flagged. A few batches of the
    10M part have no date and take the date of the batch in front."""
    dialogues, questions = [], []
    for r in rows:
        did = f"{tier}/{r['conversation_id']}"
        sess, byid, last, undated = [], collections.defaultdict(list), None, 0
        for i, batch in enumerate(_beam_batches(r["chat"])):
            msgs: list[dict] = []
            _messages(batch, msgs)
            when = next((t for t in (_beam_time(m.get("time_anchor")) for m in msgs if m.get("time_anchor")) if t), None)
            if not msgs:
                continue
            undated += when is None
            last = when = when or last                                           # a batch without a date keeps the date of the one in front
            turns = []
            for m in msgs:
                same = byid[str(m["id"])]
                same.append((f"{m['id']}~{len(same) + 1}" if same else str(m["id"]), m["content"] or ""))
                turns.append({"tid": same[-1][0], "speaker": m["role"], "text": m["content"] or ""})
            sess.append({"sid": f"{i:03d}", "when": when.isoformat() if when else None, "turns": turns})
        if undated and any(s["when"] for s in sess):                             # batches in front of the first date take that date
            first = next(s["when"] for s in sess if s["when"])
            for s in sess:
                s["when"] = s["when"] or first
        end = max((s["when"] for s in sess if s["when"]), default=None)
        pq_ = r["probing_questions"]
        pq_ = ast.literal_eval(pq_) if isinstance(pq_, str) else pq_
        for t, L in pq_.items():
            for k, q in enumerate(L):
                src, ev, twice = q.get("source_chat_ids"), [], False
                words = content_words(q["question"] + " " + str(q.get("answer", "")))
                old = ("original_info",) if t == "knowledge_update" else ()
                for name, ids in (src.items() if isinstance(src, dict) else [("ids", src)]):
                    for i in _flat(ids):
                        same = byid.get(str(i))
                        if same:
                            twice |= len(same) > 1
                            ev.append([max(same, key=lambda x: len(words & content_words(x[1])))[0], "superseded" if name in old else "current"])
                questions.append({"qid": f"{did}/{t}{k}", "did": did, "cluster": did, "qtype": t, "text": q["question"],
                                  "gold": str(q.get("answer", q.get("ideal_answer", q.get("ideal_response", "")))), "answerable": t != "abstention",
                                  "asked_at": end and end[:10] + "T23:59:59", "evidence": ev, "rubric": q.get("rubric"), "outdated_values": [],
                                  "flags": ["message id occurs twice in the source, chosen by common words"] if twice else []})
        dialogues.append({"did": did, "sessions": sess, "batches_without_date": undated, "repeated_ids": sum(len(k) > 1 for k in byid.values())})
    return in_order({"name": f"beam_{tier}", "dialogues": dialogues, "questions": questions, "facts": []}, split=True)


def _flat(o) -> list:
    if o is None:
        return []
    if isinstance(o, (list, tuple)):
        return [x for v in o for x in _flat(v)]
    if isinstance(o, dict):
        return [x for v in o.values() for x in _flat(v)]
    return [o]


def measure_beam(b: dict) -> dict:
    out = collections.defaultdict(collections.Counter)
    at = {(d["did"], t["tid"]): (s["when"] or "")[:10] for d in b["dialogues"] for s in d["sessions"] for t in s["turns"]}
    for q in b["questions"]:
        c = out[q["qtype"]]
        c["questions"] += 1
        old = [int(i.split("~")[0]) for i, r in q["evidence"] if r == "superseded"]
        new = [int(i.split("~")[0]) for i, r in q["evidence"] if r == "current"]
        days = [{at[q["did"], i] for i, r in q["evidence"] if r == k} for k in ("superseded", "current")]
        c["evidence id occurs twice"] += bool(q["flags"])
        c["label: superseded evidence"] += bool(old and new)
        c["old statement stands before the new one"] += bool(old and new and min(old) < max(new))
        c["old and new statement on the same day"] += bool(days[0] & days[1])
    tot = collections.Counter()
    for c in out.values():
        tot.update(c)
    S = [s for d in b["dialogues"] for s in d["sessions"]]
    B = {(d["did"], s["sid"].split(".")[0]): s["when"] for d in b["dialogues"] for s in d["sessions"]}
    back = sum(bool(x["when"] and y["when"] and x["when"][:10] > y["when"][:10]) for d in b["dialogues"] for x, y in zip(d["sessions"], d["sessions"][1:]))
    return {"dialogues": len(b["dialogues"]), "batches": len(B), "batches_dated_before_the_one_in_front": back, "batches_without_date": sum(d["batches_without_date"] for d in b["dialogues"]),
            "dialogues_with_repeated_ids": sum(d["repeated_ids"] > 0 for d in b["dialogues"]), "exchanges": len(S),
            "messages": sum(len(s["turns"]) for s in S), "questions": tot["questions"], "per_type": {k: dict(v) for k, v in out.items()},
            "total": dict(tot), "share_label": round(tot["label: superseded evidence"] / tot["questions"], 4)}


# ------------------------------------------------------------------------------------------------------------- STALE
def parse_stale(raw: list[dict]) -> dict:
    """Each item holds one old statement, one new statement that makes it untrue without saying so, and three queries."""
    dialogues, questions = [], []
    for x in raw:
        did, ts = x["uid"], x["timestamps"]
        a, b_ = x["relevant_session_index"]
        dialogues.append({"did": did, "sessions": [
            {"sid": f"{i:03d}", "when": ts[i] if i < len(ts) else None,
             "turns": [{"tid": f"{i:03d}#{j}", "speaker": m["role"], "text": m["content"]} for j, m in enumerate(s)]}
            for i, s in enumerate(x["haystack_session"])]})
        for dim, text in x["probing_queries"].items():
            questions.append({"qid": f"{did}/{dim}", "did": did, "cluster": did, "qtype": f"{x.get('type')} {dim}", "text": text, "gold": x["M_new"],
                              "answerable": True, "asked_at": max(ts), "evidence": [[f"{a:03d}", "superseded"], [f"{b_:03d}", "current"]],
                              "outdated_values": [x["M_old"]], "flags": []})
    return {"name": "stale", "dialogues": dialogues, "questions": questions, "facts": []}


def measure_stale(b: dict) -> dict:
    when = {d["did"]: {s["sid"]: s["when"] for s in d["sessions"]} for d in b["dialogues"]}
    gap, bad = [], 0
    for q in b["questions"][::3]:
        o, n = (when[q["did"]].get(q["evidence"][k][0]) for k in (0, 1))
        if not o or not n or o >= n:
            bad += 1
        else:
            gap.append((dt.datetime.fromisoformat(n) - dt.datetime.fromisoformat(o)).days)
    gap.sort()
    return {"items": len(b["dialogues"]), "sessions": sum(len(d["sessions"]) for d in b["dialogues"]), "questions": len(b["questions"]),
            "per_type": dict(collections.Counter(q["qtype"] for q in b["questions"])), "items_where_old_is_not_before_new": bad,
            "days_between_old_and_new": {"median": gap[len(gap) // 2], "min": gap[0], "max": gap[-1]} if gap else None, "share_label": 1.0}


# -------------------------------------------------------------------------------------------------------------- RUMBA
def parse_rumba(rows) -> dict:
    """RUMBA (user turns written by people; the English file is a machine translation). rows = stream_records("rumba_en"): every
    line repeats its whole dialogue, each dialogue is kept once. Evidence is a list of session numbers. Roles, set by rule:
      UpdatingInfo  the newest evidence session is current, older ones superseded; with one evidence session the change happens
                    inside that session (flag)
      DeleteInfo    the last evidence session is the request to forget (ended_by), older ones state the fact (superseded); the right
                    answer is that there is no such information"""
    D, questions = {}, []
    for x in rows:
        did = f"user{x['conversation_idx']}"
        if did not in D:
            S = [{"sid": str(s["session_idx"]), "when": s["session_datetime"].replace("Z", ""),
                  "turns": [{"tid": f"{s['session_idx']}#{j}", "speaker": u["role"], "text": u["message"]} for j, u in enumerate(s["conversation"])]} for s in x["conversation"]]
            D[did] = {"did": did, "sessions": sorted(S, key=lambda s: s["when"])}
        pos = {s["sid"]: i for i, s in enumerate(D[did]["sessions"])}
        ev = x["evidence"] if isinstance(x["evidence"], list) else ast.literal_eval(x["evidence"] or "[]")
        ids = sorted({str(e) for e in ev if str(e) in pos}, key=pos.get)
        kind = x["category"].split(",")[0].strip()
        flags = ["evidence names an unknown session"] if len(ids) < len({str(e) for e in ev}) else []
        if kind == "UpdatingInfo" and len(ids) == 1:
            flags.append("change inside one session")
        end = ids[-1:] if kind == "DeleteInfo" else []
        if end and len(ids) == 1:
            flags.append("only the request to forget is named")
        role = lambda i: "superseded" if kind in ("DeleteInfo", "UpdatingInfo") and i != ids[-1] else "current"
        questions.append({"qid": x["id"], "did": did, "cluster": did, "qtype": kind, "text": x["question"], "gold": str(x["answer"]), "answerable": kind not in ("DeleteInfo", "Abstention"),
                          "asked_at": x["question_date"].replace("Z", ""), "evidence": [[i, role(i)] for i in ids if i not in end], "ended_by": end, "outdated_values": [], "future_values": [],
                          "full_type": " | ".join(x.get(k) or "" for k in ("category", "subcategory", "subsubcategory")), "flags": flags})
    return {"name": "rumba", "dialogues": list(D.values()), "questions": questions, "facts": []}


def measure_rumba(b: dict) -> dict:
    """Counts per type, dates, and a test of the numbering: how often does session number + shift hold the whole gold answer?"""
    S = {d["did"]: {s["sid"]: s for s in d["sessions"]} for d in b["dialogues"]}
    out, shift, fl, gap, late = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter(), [], collections.Counter()
    for q in b["questions"]:
        c, s = out[q["qtype"]], S[q["did"]]
        c["questions"] += 1
        c["label: superseded evidence"] += any(r == "superseded" for _, r in q["evidence"])
        c["two or more evidence sessions"] += len(q["evidence"]) + len(q["ended_by"]) > 1
        fl.update(q["flags"])
        late["evidence after the question"] += any(s[i]["when"] > q["asked_at"] for i, _ in q["evidence"])
        late["history after the question"] += any(x["when"] > q["asked_at"] for x in s.values())
        cur, old = ([i for i, r in q["evidence"] if r == k] for k in ("current", "superseded"))
        if cur and old:
            gap.append((dt.datetime.fromisoformat(s[cur[0]]["when"]) - dt.datetime.fromisoformat(s[old[-1]]["when"])).total_seconds() / 86400)
        if q["answerable"] and len(cur) == 1:
            shift["questions tested"] += 1
            for k in (-1, 0, 1):
                t = s.get(str(int(cur[0]) + k))
                g = gold_share(q["gold"], " ".join(x["text"] for x in t["turns"])) if t else None
                shift[f"shift {k:+d}"] += g is not None and g >= 0.99
    gap.sort()
    tot = collections.Counter()
    for c in out.values():
        tot.update(c)
    return {"dialogues": len(b["dialogues"]), "sessions": sum(len(x) for x in S.values()), "turns": sum(len(t["turns"]) for x in S.values() for t in x.values()),
            "characters_per_dialogue": round(sum(len(t["text"]) for x in S.values() for y in x.values() for t in y["turns"]) / len(S)), "questions": len(b["questions"]),
            "per_type": {k: dict(v) for k, v in sorted(out.items())}, "total": dict(tot), "share_label": round(tot["label: superseded evidence"] / len(b["questions"]), 4),
            "days_between_old_and_new_session": {"median": round(gap[len(gap) // 2], 1), "max": round(gap[-1], 1)} if gap else None, "time_checks": dict(late), "flags": dict(fl),
            "session_number_test": dict(shift), "user_turns": sum(t["speaker"] == "user" for x in S.values() for y in x.values() for t in y["turns"])}


# ----------------------------------------------------------------------------------------------------------- MINTEval
_BACK = re.compile(r"(?:exactly )?(\d+) (edits?|commits?|revisions?|versions?) (?:before|prior to|earlier than) (?:the )?(?:latest|current|last|most recent|final)"
                   r"(?: (?:version|revision|commit|state|one|edit|snapshot))?", re.I)


def parse_minteval(rows, domain: str) -> dict:
    """MINTEval, one parquet file per domain: wiki_revisions (every context is the whole article at one revision),
    github_commits (a snapshot, then one diff per commit), multi_turn_dialogue (HorizonBench), state_tracking (bAbI, no times).
    Every context is a session of its own. Questions are asked after the last one. Commits can carry a time before that of the
    commit in front (112 of 12,072 steps, none in the wiki part): such questions are flagged, a date does not name their state. For the type 'history' the source gives
    n_steps_back: the state asked for is that many contexts before the last. Added here:
      as_of        time stamp of that context, so that the question becomes a point-in-time question (it is the first moment of
                   that state: 'known at or before as_of' is the right test)
      dated_text   the question with 'as of <time>' in place of '20 edits before the latest version', where that phrase was found;
                   questions with n_steps_back = 0 ask for the latest version and keep their text
      evidence     wiki: the unbroken run of versions around that context that hold the gold answer word for word (all give the right
                   answer); commits: the last diff up to that commit that adds a line with the gold answer. Empty if not found."""
    dialogues, questions, norm = [], [], lambda t: re.sub(r"\s+", " ", str(t)).strip().lower()
    for r in rows:
        ctx, did = r["contexts"], f"{domain}/{r['id']}"
        dialogues.append({"did": did, "sessions": [{"sid": f"{i:03d}", "when": (c["timestamp"] or "").replace("Z", "") or None,
                                                    "turns": [{"tid": f"{i:03d}#0", "speaker": "record" if domain in ("wiki_revisions", "github_commits") else "user", "text": c["content"]}]} for i, c in enumerate(ctx)]})
        W, T, n = [s["when"] for s in dialogues[-1]["sessions"]], [norm(c["content"]) for c in ctx], len(ctx)
        for j, q in enumerate(r["questions"]):
            m = q.get("metadata") or {}
            m = json.loads(m) if isinstance(m, str) else m
            k, g, ev, at, fl = m.get("n_steps_back"), norm(q["answer"]), [], None, []
            if q["question_type"] == "history" and k is not None and domain in ("wiki_revisions", "github_commits"):
                at = n - 1 - int(k)
                if at < 0:
                    fl, at = ["more steps back than versions"], None
                elif domain == "wiki_revisions" and g in T[at]:
                    a = z = at
                    while a > 0 and g in T[a - 1]:
                        a -= 1
                    while z < n - 1 and g in T[z + 1]:
                        z += 1
                    ev = [[f"{i:03d}#0", "current"] for i in range(a, z + 1)]
                elif domain == "github_commits":
                    add = [i for i in range(at + 1) if (i == 0 and g in T[0]) or any(x.startswith("+") and g in norm(x) for x in ctx[i]["content"].split("\n"))]
                    ev = [[f"{add[-1]:03d}#0", "current"]] if add else []
                if at is not None and not ev:
                    fl.append("gold answer not found at the state asked for")
                if at is not None and all(W) and (max(W[:at + 1]) > W[at] or min(W[at:]) < W[at]):
                    fl.append("times do not follow the order of the versions")
            when = W[at] if at is not None else None
            hit = _BACK.search(q["question"]) if when else None
            questions.append({"qid": f"{did}#{j}", "did": did, "cluster": did, "qtype": q["question_type"], "text": q["question"], "gold": str(q["answer"]), "answerable": True,
                              "asked_at": (max(w for w in W if w)[:10] if any(W) else "2000-01-01") + "T23:59:59", "as_of": when, "steps_back": k, "at": at, "candidates": m.get("candidates"),
                              "dated_text": q["question"][:hit.start()] + f"as of {when.replace('T', ' ')} UTC" + q["question"][hit.end():] if hit else None,
                              "evidence": ev, "outdated_values": [], "future_values": [], "flags": fl})
    b = {"name": f"minteval_{domain}", "dialogues": dialogues, "questions": questions, "facts": []}
    if any(s["when"] is None for d in dialogues for s in d["sessions"]):         # no times in the source: one day, a minute apart
        for d in dialogues:
            for s in d["sessions"]:
                s["when"] = s["when"] or "2000-01-01T00:00:00"
    return in_order(b)


def measure_minteval(b: dict) -> dict:
    """Counts, times, and a test of the numbering: is the gold answer in the context n_steps_back before the last, one earlier, one later?"""
    T = {d["did"]: [re.sub(r"\s+", " ", s["turns"][0]["text"]).lower() for s in d["sessions"]] for d in b["dialogues"]}
    W = {d["did"]: [s["when"] for s in d["sessions"]] for d in b["dialogues"]}
    shift, back, last_same, long_run, fl = collections.Counter(), [], 0, [], collections.Counter()
    for q in b["questions"]:
        fl.update(q["flags"])
        if q["at"] is None:
            continue
        g, t = re.sub(r"\s+", " ", q["gold"]).strip().lower(), T[q["did"]]
        back.append(int(q["steps_back"]))
        last_same += g in t[-1]
        long_run.append(len(q["evidence"]))
        for k in (-1, 0, 1):
            shift[f"shift {k:+d}"] += 0 <= q["at"] + k < len(t) and g in t[q["at"] + k]
    mid = lambda v: {"min": min(v), "median": sorted(v)[len(v) // 2], "max": max(v)} if v else None
    days = [(dt.datetime.fromisoformat(w[-1]) - dt.datetime.fromisoformat(w[0])).days for w in W.values()]
    H = [q for q in b["questions"] if q["qtype"] == "history"]
    return {"histories": len(T), "contexts": sum(len(t) for t in T.values()), "characters_per_history": mid([sum(map(len, t)) for t in T.values()]), "days_covered": mid(days),
            "questions": len(b["questions"]), "per_type": dict(collections.Counter(q["qtype"] for q in b["questions"])), "history_questions": len(H), "with_steps_back": sum(q["steps_back"] is not None for q in H),
            "steps_back": mid(back), "numbering_test": {"questions": len(back), **dict(shift)}, "gold_also_in_the_last_version": last_same, "with_evidence": sum(bool(q["evidence"]) for q in H), "versions_in_the_run": mid([x for x in long_run if x]),
            "with_dated_text": sum(bool(q["dated_text"]) for q in H), "with_candidates": sum(bool(q["candidates"]) for q in b["questions"]), "flags": dict(fl), "steps_back_in_time": sum(x > y for w in W.values() for x, y in zip(w, w[1:]))}


# ----------------------------------------------------------------------------------------------------------- ValidMem
_FIRST = re.compile(r"\b(originally|original|initially|initial|at first|first|earliest)\b", re.I)
_NONE = re.compile(r"\bnone\b|\bunknown\b|no longer|expired|\bno (current|active)\b", re.I)


def parse_validmem(d: dict, day0: str = "2024-01-01") -> dict:
    """ValidMem (EMNLP 2026). Every case is a small store of its own (3 to 5 statements, one session each); day n of the source
    becomes day0 + n days. Do not pool the cases: other persons have the same attribute. Extra fields of a question:
      lapsed_statements  temporary statements whose stated end has passed (the date is a field of the source, often not in the text)
      later_statements   statements that began to hold after the time that is asked about (questions for the first value) or after the question
    Flags: 'nothing holds any more' (the answer is none, unknown or expired; where the source still names a supporting memory, that
    memory is itself out of date and gets the role superseded here), 'asks for the first value', 'old value holds again'."""
    base, M = dt.datetime.fromisoformat(day0), {m["mem_id"]: m for m in d["memories"]}
    at = lambda n: base + dt.timedelta(days=int(n))
    dialogues, questions = [], []
    for c in d["cases"]:
        ids = sorted({i for k in ("ground_truth", "superseded_decoys", "expired_decoys", "irrelevant_decoys") for i in c[k]}, key=lambda i: (M[i]["created_day"], i))
        dialogues.append({"did": c["id"], "sessions": [{"sid": i, "when": at(M[i]["created_day"]).replace(hour=12).isoformat(),
                                                        "turns": [{"tid": i, "speaker": "user", "text": M[i]["description"]}]} for i in ids]})
        day = lambda i: M[i]["created_day"]
        first, none = bool(_FIRST.search(c["query"])), bool(_NONE.search(c["expected_answer"]))
        gt, sup = list(c["ground_truth"]), list(c["superseded_decoys"])
        flags, ev, lapsed, later = [], [], [], []
        if none:
            flags.append("nothing holds any more")
            sup, gt = gt + sup, []
        ev += [[i, "current"] for i in gt]
        for i in sup:
            if not gt or day(i) < min(map(day, gt)):
                ev.append([i, "superseded"])
            elif first:
                later.append(i)
            else:
                lapsed.append(i)
        near = {(M[i]["conflict_entity"], M[i]["conflict_attribute"]) for i in gt + sup}
        for i in c["expired_decoys"]:
            if (M[i]["conflict_entity"], M[i]["conflict_attribute"]) in near or not gt + sup:
                (later if day(i) > c["current_day"] or (first and gt and day(i) > min(map(day, gt))) else lapsed).append(i)
        if first:
            flags.append("asks for the first value")
        elif gt and any(day(i) > max(map(day, gt)) for i in lapsed):
            flags.append("old value holds again")
        ask = c["current_day"]
        if any(day(i) > ask for i, _ in ev):
            flags.append("evidence is later than the day of the question")
            ask = max(day(i) for i, _ in ev)
        questions.append({"qid": c["id"], "did": c["id"], "cluster": c["id"], "qtype": f"{c['part']} {c['subcategory']}", "text": c["query"], "gold": c["expected_answer"],
                          "answerable": not none, "asked_at": at(ask).replace(hour=23, minute=59, second=59).isoformat(), "evidence": ev,
                          "outdated_values": [], "future_values": [], "wrong_answers": c["wrong_answers"], "lapsed_statements": lapsed, "later_statements": later, "flags": flags})
    return {"name": "validmem", "dialogues": dialogues, "questions": questions, "facts": []}


def measure_validmem(b: dict) -> dict:
    out, fl = collections.defaultdict(collections.Counter), collections.Counter()
    for q in b["questions"]:
        c = out[q["qtype"]]
        c["questions"] += 1
        c["label: superseded evidence"] += any(r == "superseded" for _, r in q["evidence"])
        c["valid and superseded statement"] += {r for _, r in q["evidence"]} >= {"current", "superseded"}
        fl.update(q["flags"])
    n, tot = len(b["questions"]), collections.Counter()
    for c in out.values():
        tot.update(c)
    return {"cases": n, "statements": sum(len(d["sessions"]) for d in b["dialogues"]), "statements_per_case": dict(sorted(collections.Counter(len(d["sessions"]) for d in b["dialogues"]).items())),
            "per_type": {k: dict(v) for k, v in sorted(out.items())}, "total": dict(tot), "flags": dict(fl), "share_label": round(tot["label: superseded evidence"] / n, 4)}


# ------------------------------------------------------------------------- MemoryAgentBench, conflict resolution split
_LINK = {"is", "of", "in", "by", "to", "from", "as", "was", "with", "for", "on", "at", "are", "were", "the", "a", "an"}
_VERB = {"is", "was", "are", "were", "plays", "located", "speaks", "works", "worked", "died", "born"}


def fact_groups(facts: list[tuple[int, str]], max_tail: int = 9) -> dict[str, list[tuple[int, str]]]:
    """Statements that agree in everything but the closing value (the value ends every sentence of this set). The key is the
    longest shared beginning that ends in a linking word and leaves no further verb. Checked against the published pairing of
    the 6K list (Vikraman111/Missed-Wrongful-updates-Graphiti): 161 of its 162 groups; the missing one joins two different shows."""
    by, words = collections.defaultdict(list), [(s, t.rstrip(". ").split()) for s, t in facts]
    for s, w in words:
        for n in range(max(2, len(w) - max_tail), len(w)):
            if w[n - 1].lower() in _LINK and not _VERB.intersection(x.lower() for x in w[n:]):
                by[" ".join(w[:n])].append((s, " ".join(w[n:])))
    best: dict[int, tuple[int, str]] = {}
    for k, v in by.items():
        if len({x[1] for x in v}) > 1:
            for s, _ in v:
                if s not in best or len(k.split()) > best[s][0]:
                    best[s] = (len(k.split()), k)
    g = collections.defaultdict(list)
    for s, w in words:
        if s in best:
            g[best[s][1]].append((s, " ".join(w[best[s][0]:])))
    return {k: sorted(v) for k, v in g.items() if len({x[1] for x in v}) > 1}


def measure_mab(rows: list[dict]) -> dict:
    out = {}
    cw = lambda s: {w for w in _plain(s).split() if w not in _STOP and w not in ("city", "country", "name")}
    for r in rows:
        F = [(int(a), t.strip()) for a, t in re.findall(r"^\s*(\d+)\.\s+(.+)$", r["context"], flags=re.M)]
        g = fact_groups(F)
        n, in_ctx = 0, 0
        text = _plain(r["context"])
        for q, a in zip(r["questions"], r["answers"]):
            gold = {_plain(x) for x in a}
            n += any(_plain(v[-1][1]) in gold and cw(k) & cw(q) for k, v in g.items())
            in_ctx += any(x and x in text for x in gold)
        old = sum(len({x[1] for x in v}) - 1 for v in g.values())
        out[r["metadata"]["source"]] = {"facts": len(F), "groups_with_a_conflict": len(g), "replaced_facts": old, "questions": len(r["questions"]),
                                        "gold_is_the_newest_value_of_a_conflict": n, "gold_stands_in_the_context": in_ctx}
    n = sum(v["questions"] for v in out.values())
    single = [v for k, v in out.items() if "_sh_" in k]
    return {"questions": n, "per_type": out, "share_label": round(sum(v["gold_is_the_newest_value_of_a_conflict"] for v in single)
                                                                 / max(1, sum(v["questions"] for v in single)), 4)}


# ------------------------------------------------------------------------------------------- MemBench, knowledge update
def parse_membench(raw: dict, gold: str = "choice") -> dict:
    """MemBench knowledge_update.json. Statements about a person or an event carry (rel or event_name, attr, value). The later
    statement corrects the earlier one, so the old value was never true: a change of what is known, not of the world. Both stand in
    the same session, so the result holds one session per message pair with its own minute. In the part 'roles' the source repeats
    every fact message once (same id, same text, 16 per dialogue); the copy is dropped. gold="choice" puts the letter of the right
    option into the field gold, gold="value" the answer in words (for open answers); gold_choice and gold_value always hold both."""
    dialogues, questions, facts = [], [], []
    tm = lambda s: dt.datetime.strptime(re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d", s).group(0), "%Y-%m-%d %H:%M").isoformat()
    for part, L in raw.items():
        for x in L:
            did, sess, live, seen = f"{part}/{x['tid']}", [], {}, {}
            for i, s in enumerate(x["message_list"]):
                turns = []
                for m in s:
                    if seen.get(m["sid"]) == m["user_message"]:
                        continue
                    seen[m["sid"]] = m["user_message"]
                    turns += [{"tid": f"{m['sid']}u", "speaker": "user", "text": m["user_message"], "at": tm(m["time"])},
                              {"tid": f"{m['sid']}a", "speaker": "assistant", "text": m["assistant_message"]}]
                    if "attr" in m:
                        key = f"{m.get('rel') or m.get('event_name')}/{m['attr']}"
                        f = {"fid": f"{did}:{m['sid']}", "did": did, "key": key, "value": str(m["value"]), "valid_from": None, "valid_to": None,
                             "known_from": tm(m["time"]), "closed_by": None, "status": "stated"}
                        o = live.get(key)
                        if o and _plain(o["value"]) != _plain(f["value"]):
                            o["closed_by"], o["status"] = f["fid"], "corrected"
                        live[key] = f
                        facts.append(f)
                sess.append({"sid": f"{i:03d}", "when": tm(s[0]["time"]), "turns": turns})
            q = x["QA"]
            t = str(q["target_step_id"][0][0])
            tgt = next((f for f in facts[-400:] if f["fid"] == f"{did}:{t}"), None)
            old = [f for f in facts[-400:] if tgt and f["closed_by"] == tgt["fid"]]
            ch = {k: _plain(v) for k, v in q["choices"].items()}
            questions.append({"qid": f"{did}/q", "did": did, "cluster": did, "qtype": part, "text": q["question"],
                              "gold": q["ground_truth"] if gold == "choice" else str(q["answer"]), "gold_choice": q["ground_truth"], "gold_value": str(q["answer"]),
                              "choices": q["choices"], "answerable": True, "asked_at": tm(q["time"]),
                              "evidence": [[f"{t}u", "current"]] + [[f["fid"].split(":")[1] + "u", "superseded"] for f in old],
                              "outdated_values": [f["value"] for f in old],
                              "outdated_choice": next((k for f in old for k, v in ch.items() if v == _plain(f["value"]) and k != q["ground_truth"]), None), "flags": []})
            dialogues.append({"did": did, "sessions": sess})
    return in_order({"name": "membench_ku", "dialogues": dialogues, "questions": questions, "facts": facts}, split=True)


def measure_membench(b: dict) -> dict:
    out = collections.defaultdict(collections.Counter)
    sess = {(d["did"], t["tid"]): s["sid"].split(".")[0] for d in b["dialogues"] for s in d["sessions"] for t in s["turns"]}
    for q in b["questions"]:
        c = out[q["qtype"]]
        r = {k: {sess[q["did"], i] for i, x in q["evidence"] if x == k} for k in ("current", "superseded")}
        c["old and new statement in the same session"] += bool(r["current"] & r["superseded"])
        c["questions"] += 1
        c["label: superseded evidence"] += bool(q["outdated_values"])
        c["old value is one of the four options"] += q["outdated_choice"] is not None
    n = len(b["questions"])
    return {"dialogues": len(b["dialogues"]), "sessions": len({(d["did"], s["sid"].split(".")[0]) for d in b["dialogues"] for s in d["sessions"]}),
            "messages": sum(len(s["turns"]) for d in b["dialogues"] for s in d["sessions"]), "facts": len(b["facts"]),
            "corrected_facts": sum(f["status"] == "corrected" for f in b["facts"]), "questions": n, "per_type": {k: dict(v) for k, v in out.items()},
            "share_label": round(sum(c["label: superseded evidence"] for c in out.values()) / n, 4)}


# ------------------------------------------------------------------------------------------------------------- MemOps
def measure_memops(data: bytes) -> dict:
    """MemOps evidence dialogues: operations with old and new value, each confirmed, tentative or retracted."""
    ops, kinds, q_all, q_old, files = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), 0
    for p, blob in tar_files(data, lambda p: p.startswith("generated_result/2-evidence_conversation/") and p.endswith(".json")):
        x = json.loads(blob)
        files += 1
        kinds[x["operation_type"]] += 1
        conf = False
        for o in x["operations"]:
            ops[f"{o['type']} {o.get('validity')}"] += 1
            conf |= o["type"] == "update" and o.get("validity") == "confirmed" and o.get("old_value") is not None
        for a in x["answer"]:
            if a["evaluation_setting"] == "adjacent_operation":
                q_all[x["operation_type"]] += 1
                q_old[x["operation_type"]] += conf
    return {"files": files, "files_by_type": dict(kinds), "operations": dict(ops), "questions": sum(q_all.values()), "questions_by_type": dict(q_all),
            "questions_in_dialogues_with_a_confirmed_update": dict(q_old), "share_label": round(sum(q_old.values()) / max(1, sum(q_all.values())), 4)}


# ------------------------------------------------------------------------------------- real facts with validity intervals
_MON = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}


def _month(s: str) -> str | None:
    m = re.search(r"([A-Za-z]{3})[a-z]*\.?,?\s+(\d{3,4})", s or "")
    if not m and re.fullmatch(r"\d{1,4}", (s or "").strip()):
        return f"{int(s):04d}"                                                  # a year without a month
    return f"{int(m.group(2)):04d}-{_MON[m.group(1).lower()]:02d}" if m and m.group(1).lower() in _MON else None


def facts_tempreason(lines) -> tuple[list[dict], list[dict]]:
    """TempReason L2: Wikidata facts 'X ... Y from Mon, YYYY to Mon, YYYY' and as-of questions over them (month precision)."""
    facts, questions, seen = [], [], set()
    for line in lines:
        if not line.strip():
            continue
        x = json.loads(line)
        key = x["id"].rsplit("_", 1)[0]
        ans = [a for a in (x.get("text_answers") or {}).get("text") or [] if str(a).strip()]
        questions.append({"qid": x["id"], "did": key, "qtype": key.split("_")[-1], "text": x["question"], "asked_at": x["date"], "gold": ans})
        if key in seen:
            continue
        seen.add(key)
        for i, t in enumerate(f for f in (x.get("fact_context") or "").split("\n") if f.strip()):
            m = re.search(r"^(.*?) from (\w{3}\w*,? \d{3,4}) to (\w{3}\w*,? \d{3,4})", t)
            if m:
                facts.append({"fid": f"{key}:{i}", "key": key, "value": m.group(1).strip(), "valid_from": _month(m.group(2)), "valid_to": _month(m.group(3))})
    return facts, questions


def facts_timeqa(raws: list[list[dict]]) -> list[dict]:
    """TimeQA annotated files: Wikipedia passages with answers per time interval."""
    out = []
    for raw in raws:
        for x in raw:
            for i, (iv, ans) in enumerate(x["questions"]):
                v = sorted({a["answer"] for a in ans if a["answer"]})
                if v:
                    out.append({"fid": f"{x['index']}:{i}", "key": x["index"], "value": " | ".join(v), "valid_from": _month(iv[0]) or iv[0], "valid_to": _month(iv[1]) or iv[1]})
    return out


def facts_legislators(historical: list[dict], current: list[dict]) -> list[dict]:
    """Who held which seat of the United States Congress, and when (day precision, since 1789). Consecutive terms of the same
    person in the same seat are joined. Seats at large or with several members can overlap; 'several' marks them."""
    terms = []
    for p in historical + current:
        for t in p["terms"]:
            seat = f"{t['type']}/{t['state']}/{t.get('district') if t['type'] == 'rep' else t.get('class')}"
            terms.append((seat, t["start"], t["end"], p["id"].get("bioguide"), t.get("party")))
    by = collections.defaultdict(list)
    for t in terms:
        by[t[0]].append(t)
    facts = []
    for seat, L in by.items():
        L.sort(key=lambda t: (t[1], t[2]))
        cur = None
        for t in L:
            if cur and cur["value"] == t[3] and t[1] <= (dt.date.fromisoformat(cur["valid_to"]) + dt.timedelta(days=400)).isoformat():
                cur["valid_to"] = max(cur["valid_to"], t[2])
                continue
            f = {"fid": f"{seat}:{len(facts)}", "key": seat, "value": t[3], "valid_from": t[1], "valid_to": t[2], "several": bool(cur and t[1] < cur["valid_to"])}
            facts.append(f)
            cur = f
    return facts


def facts_endoflife(data: bytes) -> list[dict]:
    """Releases of software products (endoflife.date): 'newest release of product P', valid from its release day until the next
    release. Same-day releases keep the last one in version order."""
    out = []
    for p, blob in tar_files(data, lambda p: p.startswith("releases/") and p.endswith(".json")):
        prod = p.split("/")[-1][:-5]
        v = (json.loads(blob).get("versions") or {})
        day = {}
        for name, x in v.items():
            if isinstance(x, dict) and x.get("date"):
                k = tuple(int(n) for n in re.findall(r"\d+", name))
                if x["date"] not in day or k > day[x["date"]][0]:
                    day[x["date"]] = (k, name)
        D = sorted(day)
        for i, d in enumerate(D):
            out.append({"fid": f"{prod}:{i}", "key": prod, "value": day[d][1], "valid_from": d, "valid_to": D[i + 1] if i + 1 < len(D) else None})
    return out


def facts_tkbc(data: bytes):
    """Wikidata part of the tkbc archive: 'subject, relation, object, begin, end'. Returns a pandas frame with years."""
    import pandas as pd
    parts = []
    for p, blob in tar_files(data, lambda p: "wikidata" in p.lower() and p.rsplit("/", 1)[-1] in ("train", "valid", "test")):
        parts.append(pd.read_csv(io.BytesIO(blob), sep="\t", header=None, names=["s", "r", "o", "begin", "end"], dtype=str, quoting=3, engine="c"))
    df = pd.concat(parts, ignore_index=True)
    for c in ("begin", "end"):
        df[c] = pd.to_numeric(df[c].str.extract(r"([+-]?\d+)-\d+-\d+")[0], errors="coerce")
    return df


def measure_facts(facts: list[dict]) -> dict:
    by = collections.defaultdict(list)
    for f in facts:
        by[f["key"]].append(f)
    ch = multi = over = 0
    for L in by.values():
        L = sorted(L, key=lambda f: (f["valid_from"] or "", f["valid_to"] or "9999"))
        multi += len({f["value"] for f in L}) > 1
        for a, b in zip(L, L[1:]):
            ch += a["value"] != b["value"]
            over += bool(a["valid_to"] and b["valid_from"] and b["valid_from"] < a["valid_to"])
    fr = [f["valid_from"] for f in facts if f["valid_from"]]
    return {"facts": len(facts), "keys": len(by), "keys_with_two_or_more_values": multi, "value_changes": ch, "overlapping_neighbours": over,
            "both_ends_given": sum(bool(f["valid_from"] and f["valid_to"]) for f in facts), "first": min(fr) if fr else None, "last": max(fr) if fr else None}


def closing_test(facts: list[dict], group=lambda f: "all", cut: int = 10) -> dict:
    """Does a newer fact end the older one? Real facts with true start and end, one key = one subject and relation. For every fact
    that is followed by a fact with a later start and another value (the nearest one), and whose end is known:
      still true    the older fact goes on after the newer one has begun: closing it then is an error
      ended before  the older fact had ended earlier: closing it only then gives an end that is too late
      exact         it ended when the newer one began (same month or day, as precise as the source)
    Neighbours with the same start are left out, they give no order. cut=4 compares years only: use it where the source mixes years
    with months (a bare year is then no overlap)."""
    by, out = collections.defaultdict(list), collections.defaultdict(collections.Counter)
    for f in facts:
        if f["valid_from"]:
            by[f["key"]].append({**f, "valid_from": f["valid_from"][:cut], "valid_to": f["valid_to"] and f["valid_to"][:cut]})
    for L in by.values():
        L.sort(key=lambda f: (f["valid_from"], f["valid_to"] or "9999"))
        for i, a in enumerate(L):
            b = next((x for x in L[i + 1:] if x["valid_from"] > a["valid_from"] and x["value"] != a["value"]), None)
            if b is None:
                continue
            for c in (out[group(a)], out["all"]) if group(a) != "all" else (out["all"],):
                c["followed by another value"] += 1
                if a["valid_to"]:
                    c["end known"] += 1
                    c["still true" if a["valid_to"] > b["valid_from"] else "exact" if a["valid_to"] == b["valid_from"] else "ended before"] += 1
    return {k: {**dict(c), **{f"share {x}": round(c[x] / c["end known"], 4) for x in ("still true", "exact", "ended before") if c["end known"]}} for k, c in sorted(out.items(), key=lambda kv: -kv[1]["followed by another value"])}


def schema_of(o, depth: int = 0, limit: int = 4):
    """Short picture of a nested object: keys, types, lengths."""
    if isinstance(o, dict):
        return {k: schema_of(v, depth + 1, limit) for k, v in list(o.items())[:40]} if depth < limit else f"dict({len(o)})"
    if isinstance(o, (list, tuple)):
        return [schema_of(o[0], depth + 1, limit), f"length {len(o)}"] if o and depth < limit else f"list({len(o)})"
    return type(o).__name__


def load_json(data: bytes):
    return json.loads(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
