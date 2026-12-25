# Eskir

**Should the memory of an AI agent overwrite an outdated fact at once, or keep both notes and decide when a question comes? Eskir predicts which of the two gives more right answers.**

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation.

<!-- project: badges -->
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![verification](https://github.com/ilkimaydar/Eskir/actions/workflows/ci.yml/badge.svg)](https://github.com/ilkimaydar/Eskir/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Eskir/blob/main/Eskir_Quickstart.ipynb)
[![Benchmarks in Colab](https://img.shields.io/badge/Colab-Benchmarks-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Eskir/blob/main/Eskir_Benchmarks.ipynb)
[![Demo](https://img.shields.io/badge/Hugging_Face-Demo-FFD21E)](https://huggingface.co/spaces/ilkimaydar/Eskir-demo)
<!-- end -->

**Eskir** (Turkish for "it goes out of date") decides what a memory of dated notes should do when a new note seems to replace an old one. If the memory hides the old note at once, later questions may miss a fact that they need. If it keeps everything, outdated facts stand beside current ones. Eskir computes beforehand which of the two costs more right answers:

<p align="center"><img src="results_eskir/figures/case.png" width="560" alt="Time line of five employers of one person. A memory that closes the old note when a new one arrives shows Michigan in 1968, where Jerusalem is right, and Berkeley for 1985, where Vancouver is right."></p>

One person, five employers. A memory that closes the old note whenever a new one arrives answers both questions wrongly.

1. **A cost model for designs** (`foretell`, `choose`). Four counted error rates of a design and four losses of the model that reads the notes give the expected change in accuracy.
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

prints

```text
hide an old note only if fewer than 24% of the questions need it
hide on arrival: False
mark, and use the mark for questions about the present: True
close at once: +0.5 points against showing all notes
mark and route: +7.1 points against showing all notes
choose: mark and route
```

### In place of "overwrite when the fact changes"

`Memory` runs seven designs. They differ in when they look:

| design | when a note arrives | when a question comes |
|---|---|---|
| show all | nothing | nothing is hidden |
| close at once | a test hides the old note for good | nothing |
| mark and route | the test only marks the old note | a router hides marked notes if the question is about the present |
| test when asked | nothing | the test runs on the notes that were found |

"Test and route" adds the router to the last one. Two more close or mark only the kinds of fact that you list (`eskir.DESIGNS`).

You give `Memory` two functions, usually a call of a language model each: one says whether a new note replaces an old one, the other whether a question concerns the past.

```python
from eskir import Memory, Note

m = Memory("mark and route",                                # or "close at once", "test when asked", ... see eskir.DESIGNS
           replaces=lambda old, new, question: old.kind == new.kind,
           about_past=lambda question: "did" in question.split())
m.arrive(Note("Ada works for the city library", valid=2019, kind="employer"))
m.arrive(Note("Ada works for the university press", valid=2024, kind="employer"))

print([(n.valid, n.text) for n in m.ask("Who does Ada work for?")])
print([(n.valid, n.text) for n in m.ask("Who did Ada work for in 2021?")])
```

prints

```text
[(2024, 'Ada works for the university press')]
[(2019, 'Ada works for the city library'), (2024, 'Ada works for the university press')]
```

## What we measured

**The forecast.** Others published what 14 memories answered about 150 facts that had changed (StaleBench). From counted error rates alone the cost model foretells how much each memory gains over showing all notes:

| names in the printed notes | mean error of the forecast | error of "nothing changes" |
|---|---|---|
| full names | 2.7 points | 24.9 points |
| short forms | 9.4 points | 22.0 points |

**Marks against hiding.** We ran two small models (Qwen3 with 1.7 and 4 billion parameters) on questions that also ask about the past. Marks that are set when a note arrives, read with a plain rule that recognises such questions, beat hiding at once on all four sets: by 7 points on histories of real facts, by 9 on the same with the larger model, and by 8 and 7 points on two sets of dialogues (27 to 75 questions each). In the dialogues nothing beat showing all notes.

<p align="center"><img src="results_eskir/figures/eager.png" width="520" alt="Differences in accuracy against hiding at once, in points with 95 percent intervals, on four sets of questions: marks set on arrival gain 7 to 9 points with a plain rule as router; a test that waits for the question loses 58 points on one set; showing all notes is ahead on both sets of dialogues."></p>

All tables: [`results_eskir/tables/tables.md`](results_eskir/tables/tables.md).

## Where it does not help

* **Outdated notes do no harm.** Measure the loss *b* of your reading model first. If it is near zero, show all notes; there is nothing to choose. That is so when dates are printed beside short facts: the reading models of the published answers then lost almost nothing to outdated notes, and a needed note that was hidden by mistake still cost the answer nearly every time.
* **Many questions concern the past.** A memory that hides notes on arrival then loses more than it gains, whatever its test is worth.
* **Marking needs something that recognises a question about the past.** On histories of real facts both Qwen3 models took every such question for a present one, and the marks were worth no more than hiding. The plain rule made no error there, but our questions name a date, which people seldom do: in LongMemEval a rule that looks for dates found none of 17. We added the rules when all results were known.
* **A test that waits for the question can do far worse.** On one set of dialogues (Memora) it ended 31 points below marks set on arrival (95 percent interval 14 to 49). At that moment later notes stand beside the right one, and 16 of 17 questions about the present lost the note that they needed.
* **A small model hardly uses the dates of long notes.** We exchanged the two dates in 64 pairs of notes from real dialogues and left everything else in place. The smaller Qwen3 then gave the same answer word for word 53 times.
* **Single memories can miss the forecast by far.** For Mem0 2.0.11 with short names the model foretold a change of -7.7 points, and +15.1 were measured.
* **Our own check is small.** The designs that the cost model chose lost 2.6 points less than showing all notes, and the 95 percent interval from -0.2 to 5.2 holds zero.
* The rates have to be counted on questions like those of the later use, and the losses belong to one reading model and one way of printing the notes.

## Notebooks for Google Colab

[`Eskir_Quickstart.ipynb`](Eskir_Quickstart.ipynb) shows the threshold and the choice of a design in half a minute. [`Eskir_Benchmarks.ipynb`](Eskir_Benchmarks.ipynb) repeats our measurements: it fetches the public answers of other groups, runs the cost model on them, and compares each main number, one line each, PASS or FAIL. A processor is enough for both, and no sign-in to any service is needed.

## Reproducing the experiments

### Hardware

| part | machine | time |
|---|---|---|
| package, verification, tables, figures | any computer with two processors | minutes |
| cost model on published answers, counts on TempReason | the same, 200 MB of public files | minutes |
| all runs | Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13 | 16.1 hours together |

No graphics processor was used. The language models are Qwen3 files of 1.7 and 4 billion parameters that run on the processor.

### 1. Set-up and verification

```bash
git clone https://github.com/ilkimaydar/Eskir && cd Eskir
pip install ".[dev]"
python verify_eskir_theory.py       # every statement behind the cost model, counted on random cases in exact fractions
python verify_eskir_harness.py      # modules, stored predictions, unit tests, recount of the printed numbers, tables, figures
```

### 2. The runs

[`results_eskir/runs.md`](results_eskir/runs.md) is the table of the 15 runs with their commands and minutes, 16.1 hours together. `python run_eskir_benchmarks.py --run NAME` starts one inside [`study/`](study), the complete archive of the experiments.

### 3. Tables and figures from the stored results

```bash
python export_eskir_tables.py       # results_eskir/tables/tables.md
python plot_eskir_figures.py        # results_eskir/figures/*.pdf and *.png
```

## Results in this repository

* [`results_eskir/tables/`](results_eskir/tables): the numbers behind our tables and figures as CSV, `tables.json` (how each table is printed), `tables.md`.
* [`results_eskir/figures/`](results_eskir/figures): our figures.
* [`study/results/`](study/results): what every run wrote, one row per question where a model answered (not only means), with [`study/results/paper/printed_numbers.csv`](study/results/paper/printed_numbers.csv), which names the file behind each number that we give.

## Structure

* [`eskir/`](eskir): the package. `design.py` (cost model, threshold, choice), `waiting.py` (value of waiting for the question; module of the experiments), `limit.py` (cut with a promised limit; module of the experiments), `memory.py` (the designs), `selftest.py`.
* [`study/`](study): programs, plans, prompts, tests and results of the experiments; start with [`study/README.md`](study/README.md) and [`study/DATA_SOURCES.md`](study/DATA_SOURCES.md) (addresses, versions, checksums and licences of all public data).
* [`project.json`](project.json) with name, author, version and addresses; [`sync_metadata.py`](sync_metadata.py) writes them into all other files.
* [`verify_eskir_theory.py`](verify_eskir_theory.py), [`verify_eskir_harness.py`](verify_eskir_harness.py), [`run_eskir_benchmarks.py`](run_eskir_benchmarks.py), [`export_eskir_tables.py`](export_eskir_tables.py), [`plot_eskir_figures.py`](plot_eskir_figures.py), [`figures/`](figures) (one program per figure), [`tests/`](tests) (the model, the promised limit and every design of the memory against their definitions, on questions and notes that hypothesis draws, `python -m pytest tests`).

## Questions and faults

Open an issue at https://github.com/ilkimaydar/Eskir/issues with the command, its whole output and the versions of Python and numpy, or write to ilkim.aydar@udc.edu.

## Citation

<!-- project: citation -->
```bibtex
@software{aydar2026eskir,
  author = {Aydar, Ilkim},
  title = {Eskir: predicts whether the memory of an AI agent should overwrite an outdated fact at once or decide when a question comes},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/ilkimaydar/Eskir},
  note = {a manuscript that describes the method is in preparation}
}
```
<!-- end -->

## Licence

Programs: [MIT](LICENSE). Texts, plans, figures and results: [CC BY 4.0](LICENSE-TEXTS.md). [`THIRD_PARTY.md`](THIRD_PARTY.md) names the parts that follow the work of others. No data sets of others are contained; [`study/DATA_SOURCES.md`](study/DATA_SOURCES.md) names address, version, checksum and licence of each, and the programs stop if a file is missing or differs.

## How it was made

Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
