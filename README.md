# Eskir

**Works out beforehand whether an assistant that keeps notes should hide an old note at once when a new one arrives, or decide when a question comes.**

Kept by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation.

<!-- project: badges -->
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![verification](https://github.com/ilkimaydar/Eskir/actions/workflows/ci.yml/badge.svg)](https://github.com/ilkimaydar/Eskir/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Eskir/blob/main/Eskir_Quickstart.ipynb)
[![Benchmarks in Colab](https://img.shields.io/badge/Colab-Benchmarks-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Eskir/blob/main/Eskir_Benchmarks.ipynb)
[![Demo](https://img.shields.io/badge/Hugging_Face-Demo-FFD21E)](https://huggingface.co/spaces/ilkimaydar/Eskir-demo)
<!-- end -->

**Eskir** (Turkish for "it goes out of date") decides what a memory of dated notes should do when a new note seems to replace an old one. If the memory hides the old note at once, later questions may miss a fact that they need. If it keeps everything, outdated facts stand beside current ones. Eskir computes beforehand which of the two costs more right answers:

1. **A cost model for designs** (`foretell`, `choose`). Four counted error rates of a design and four losses of the model that reads the notes give the expected change in accuracy. For 14 memories whose answers others published, it missed the measured change by 2.7 points on average for full names and by 9.4 for short ones, where the assumption that nothing changes misses it by 24.9 and 22.0.
2. **A threshold for hiding** (`threshold`, `may_close`, `may_mark`). Hiding an old note pays only if fewer than *b* / (*b* + *c*) of the questions still need it, where *b* is what an outdated note costs the reader and *c* what a missing one costs. A memory that marks the note and applies the mark to questions about the present can use this threshold whatever the mix of questions; a memory that hides the note on arrival cannot.

## Installation and quick start

```bash
pip install git+https://github.com/ilkimaydar/Eskir      # Python 3.10 or newer, needs numpy only
python -m eskir.selftest  # less than a second
```

```python
from eskir import Rates, Reader, choose, foretell, may_close, may_mark, threshold

# what one note costs the reading model, in shares of right answers (values of an example; measure yours on a few hundred controlled questions)
reader = Reader(b=0.18, c=0.57, c1=0.40, c0=0.50)
print(f"hide an old note only if fewer than {threshold(reader):.0%} of the questions need it")

# example: an old job still holds in 10 percent of the changes, and one question in five asks about the past
print("hide on arrival:", may_close(still_holds=0.10, reader=reader, past=0.20))
print("mark, and use the mark for questions about the present:", may_mark(still_holds=0.10, reader=reader))

# two designs with their error rates (example; count yours on labelled questions). p1: outdated notes gone; p2, p3, p4: a needed note gone
designs = {"close at once": Rates(p1=0.85, p2=0.05, p3=0.80, p4=0.01), "mark and route": Rates(p1=0.75, p2=0.05, p3=0.10, p4=0.01)}
for name, rates in designs.items():
    print(f"{name}: {100 * foretell(rates, reader, past=0.20, others=2):+.1f} points against showing all notes")
print("choose:", choose(designs, reader, past=0.20, others=2).design)
```

### In place of "overwrite when the fact changes"

`Memory` runs every design of our experiments. You give it two functions, usually a call of a language model each: one says whether a new note replaces an old one, the other whether a question concerns the past.

```python
from eskir import Memory, Note

m = Memory("mark and route",                                # or "close at once", "test when asked", ... see eskir.DESIGNS
           replaces=lambda old, new, question: old.kind == new.kind,
           about_past=lambda question: "did" in question.split())
m.arrive(Note("Ada works for the city library", valid=2019, kind="employer"))
m.arrive(Note("Ada works for the university press", valid=2024, kind="employer"))

print([n.text for n in m.ask("Who does Ada work for?")])                   # the press
print([n.text for n in m.ask("Who did Ada work for in 2021?")])            # both notes, with their years
```

## Notebooks for Google Colab

`Eskir_Quickstart.ipynb` shows the threshold and the choice of a design in half a minute. `Eskir_Benchmarks.ipynb` repeats our measurements: it fetches the public answers of other groups, runs the cost model on them, and compares each main number of our experiments, one line each, PASS or FAIL. A processor is enough for both, and no sign-in to any service is needed.

## Reproducing the experiments

### Hardware

| part | machine | time |
|---|---|---|
| package, verification, tables, figures | any computer with two processors | minutes |
| cost model on published answers, counts on TempReason | the same, 200 MB of public files | minutes |
| all runs | Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13 | 14.9 hours together |

No graphics processor was used. The language models are Qwen3 files of 1.7 and 4 billion parameters that run on the processor.

### 1. Set-up and verification

```bash
git clone https://github.com/ilkimaydar/Eskir && cd Eskir
pip install ".[dev]"
python verify_eskir_theory.py       # every statement of the supplement, counted on random cases in exact fractions
python verify_eskir_harness.py      # modules, stored predictions, unit tests, recount of the printed numbers, tables, figures
```

### 2. The runs

`python run_eskir_benchmarks.py --list` names every run with its command, `--run NAME` starts one inside `study/`, the complete archive of the experiments.

| run | what | minutes |
|---|---|---|
| MEM-33 | TempReason, tkbc archive, seats of the US Congress, software versions: does the old fact still hold | 1.3 |
| MEM-35 | Wikidata: how often the old fact is still true when the new one begins (nine relations) | 73.7 |
| MEM-41 | the same from the service of Wikidata itself (head of state) | 100.9 |
| MEM-38b | 81,888 dated questions about Wikidata, with every rule of closing | 62.5 |
| MEM-31 | ordinary turns that a similarity rule closes, three sets of dialogues | 13.0 |
| MEM-17f | lists of five memories of the seven rules of StaleBench | 0.8 |
| MEM-18 | published rules on the histories of LongMemEval | 294.6 |
| MEM-01r1 | losses of Qwen3-1.7B and Qwen3-4B, first part | 122.2 |
| MEM-01s | losses of Qwen3-1.7B, the rest | 70.0 |
| MEM-01t | losses of Qwen3-1.7B, cut answers read again | 20.3 |
| MEM-S1 | real histories: tests, routes and answers of one small model (GGUF file with 8 bits, llama.cpp on 8 threads) | 27.0 |
| MEM-S4 | real histories: tests, routes and answers of one small model (GGUF file with 8 bits, llama.cpp on 8 threads) | 46.1 |
| MEM-S2 | ValidMem: tests, routes and answers of one small model (GGUF file with 8 bits, llama.cpp on 8 threads) | 17.9 |
| MEM-S3a | Memora: tests, routes and answers of one small model (GGUF file with 8 bits, llama.cpp on 8 threads) | 19.2 |
| MEM-S3b | Memora: tests, routes and answers of one small model (GGUF file with 8 bits, llama.cpp on 8 threads) | 18.9 |
| MEM-R1 | the router once more, with the day of asking in its prompt: tests, routes and answers of one small model (GGUF file with 8 bits, llama.cpp on 8 threads) | 5.7 |

### 3. Tables and figures from the stored results

```bash
python export_eskir_tables.py       # results_eskir/tables/tables.md
python plot_eskir_figures.py        # results_eskir/figures/*.pdf and *.png
```

## Results in this repository

* `results_eskir/tables/`: the numbers behind our tables and figures as CSV, `tables.json` (how each table is printed), `tables.md`.
* `results_eskir/figures/`: our figures.
* `study/results/`: what every run wrote, one row per question where a model answered (not only means), with `printed_numbers.csv`, which names the file behind each number of the text.

## Structure

* `eskir/`: the package. `design.py` (cost model, threshold, choice), `waiting.py` (value of waiting for the question; module of the experiments), `limit.py` (cut with a promised limit; module of the experiments), `memory.py` (the designs), `selftest.py`.
* `study/`: programs, plans, prompts, tests and results of the experiments; start with `study/README.md` and `study/DATA_SOURCES.md` (addresses, versions, checksums and licences of all public data).
* `project.json` with name, author, version and addresses; `sync_metadata.py` writes them into all other files.
* `verify_eskir_theory.py`, `verify_eskir_harness.py`, `run_eskir_benchmarks.py`, `export_eskir_tables.py`, `plot_eskir_figures.py`, `figures/` (one program per figure).

## Where it does not help

* **Dates are printed beside short facts.** The reading models of the published answers then lost almost nothing to outdated notes, so hiding them gained almost nothing, and a needed note that was hidden by mistake still cost the answer nearly every time.
* **Many questions concern the past.** A memory that hides notes on arrival then loses more than it gains, whatever its test is worth.
* **Single memories can miss the forecast by far.** For Mem0 2.0.11 with short names the model foretold a change of -7.7 points, and +15.1 were measured.
* **Our own check is small.** On the held-back questions the designs that the model chose lost 2.6 points less than showing all notes, and the 95 percent interval from -0.2 to 5.2 holds zero. On published answers of gpt-4o the interval of the same difference holds zero as well.
* **Marking needs something that tells a question about the past from one about the present.** On histories of real facts (TempReason) both Qwen3 models of our runs took every past question for a present one, the larger one 30 of 30. A mark on the old note was then worth no more than hiding it, and the day of the question in the prompt did not mend this. A plain rule that looks for a date in the question (`study/src/evaluation/router_rules.py`) made no error there: with marks set on arrival and this rule the larger model gained 9.4 points over hiding at once (95 percent interval 5.6 to 13.5). The rule was added afterwards, when all results were known, and our past questions name a date, which people seldom do. In the 78 update questions of LongMemEval it found none of the 17 about the past.
* **A test that waits for the question can do far worse.** On the Memora dialogues it ends 58.3 points below hiding at once (95 percent interval 31.8 to 81.1), even if it is told which questions are about the past. The small model calls nearly every pair of notes a change, and at that moment later notes stand beside the right one: 16 of 17 questions about the present lose the note they need.
* The rates have to be counted on questions like those of the later use, and the losses belong to one reading model and one way of printing the notes.

## Citation

<!-- project: citation -->
```bibtex
@software{aydar2026eskir,
  author = {Aydar, Ilkim},
  title = {Eskir: whether an assistant should hide an old note at once or decide when a question comes},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/ilkimaydar/Eskir},
  note = {a manuscript that describes the method is in preparation}
}
```
<!-- end -->

## Licence

Programs: [MIT](LICENSE). Texts, plans, figures and results: [CC BY 4.0](LICENSE-TEXTS.md). `THIRD_PARTY.md` names the parts that follow the work of others. No data sets of others are contained; `study/DATA_SOURCES.md` names address, version, checksum and licence of each, and the programs stop if a file is missing or differs.

## How it was made

Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
