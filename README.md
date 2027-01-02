# Eskir

**Should the memory of an AI agent overwrite an outdated fact at once, or keep both notes and decide when a question comes? Eskir forecasts which of the two gives more right answers; the forecast can miss, above all for small differences.**

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation.

<!-- project: badges -->
[![Website](https://img.shields.io/badge/Website-open-1f4b7a)](https://ilkimaydar.github.io/Eskir/)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![verification](https://github.com/ilkimaydar/Eskir/actions/workflows/ci.yml/badge.svg)](https://github.com/ilkimaydar/Eskir/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Eskir/blob/main/Eskir_Quickstart.ipynb)
[![Benchmarks in Colab](https://img.shields.io/badge/Colab-Benchmarks-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Eskir/blob/main/Eskir_Benchmarks.ipynb)
[![Demo](https://img.shields.io/badge/Hugging_Face-Demo-FFD21E)](https://huggingface.co/spaces/ilkimaydar/Eskir-demo)
<!-- end -->

**Eskir** (Turkish for "it goes out of date") decides what a memory of dated notes should do when a new note seems to replace an old one. If the memory hides the old note at once, later questions may miss a fact that they need. If it keeps everything, outdated facts stand beside current ones. Eskir forecasts which of the two costs more right answers:

<p align="center"><img src="results_eskir/figures/case.png" width="560" alt="Time line of five employers of one person. A memory that closes the old note when a new one arrives shows Michigan in 1968, where Jerusalem is right, and Berkeley for 1985, where Vancouver is right."></p>

One person, five employers. A memory that closes the old note whenever a new one arrives answers both questions wrongly.

1. **A cost model for designs** (`foretell`, `choose`). Four counted error rates of a design and four losses of the model that reads the notes give the expected change in accuracy.
2. **A threshold for hiding** (`threshold`, `may_close`, `may_mark`). Hiding an old note pays only if fewer than *b* / (*b* + *c*) of the questions still need it, where *b* is what an outdated note costs the reader and *c* what a missing one costs. A memory that marks the note and applies the mark to questions about the present can use this threshold whatever the mix of questions, if it recognises the questions about the past; a memory that hides the note on arrival cannot.

**Older and neighbouring work.** Setting two losses against each other is old: weather forecasters price a perfect forecast that way, and [ERRAND](https://arxiv.org/abs/2609.29545) (Wu, Ding and Huang, 2026) prices a second look at a stored belief with the same formula. Marking replaced notes and sorting the questions is known from MemFSM (EMNLP 2026) and, with rules in place of a model, from [A-TMA](https://arxiv.org/abs/2607.01935) (Shi, Tang and Tung, 2026). What Eskir adds is the forecast of right answers from counted errors and measured losses.

## Installation and quick start

```bash
# Python 3.10 or newer, needs numpy only
pip install git+https://github.com/ilkimaydar/Eskir
python -m eskir.selftest  # less than a second
```

```python
from eskir import Rates, Reader, choose, foretell, may_close, may_mark, threshold

# what one note costs the reading model, in shares of right answers (values of an example;
# measure yours on a few hundred controlled questions)
reader = Reader(b=0.18, c=0.57, c1=0.40, c0=0.50)
print(f"hide an old note only if fewer than {threshold(reader):.0%} of the questions need it")

# example: an old job still holds in 10 percent of the changes,
# and one question in five asks about the past
print("hide on arrival:", may_close(still_holds=0.10, reader=reader, past=0.20))
print("mark, and use the mark for questions about the present:",
      may_mark(still_holds=0.10, reader=reader))

# two designs with their error rates (example; count yours on labelled questions)
# p1: outdated notes gone; p2, p3, p4: a needed note gone
designs = {"close at once": Rates(p1=0.85, p2=0.05, p3=0.80, p4=0.01),
           "mark and route": Rates(p1=0.75, p2=0.05, p3=0.10, p4=0.01)}
for name, rates in designs.items():
    change = 100 * foretell(rates, reader, past=0.20, others=2)
    print(f"{name}: {change:+.1f} points against showing all notes")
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

`Memory` runs eight designs. They differ in when they look:

| design | when a note arrives | when a question comes |
|---|---|---|
| show all | nothing | nothing is hidden |
| print marks | the test only marks the old note | nothing is hidden, and "(replaced on ...)" stands behind each marked note |
| close at once | a test hides the old note for good | nothing |
| mark and route | the test only marks the old note | a router hides marked notes if the question is about the present |
| test when asked | nothing | the test runs on the notes that were found |

"Test and route" adds the router to the last one. Two more close or mark only the kinds of fact that you list (`eskir.DESIGNS`).

You give `Memory` two functions, usually a call of a language model each: one says whether a new note replaces an old one, the other whether a question concerns the past.

```python
from eskir import Memory, Note

# or "print marks", "close at once", ... see eskir.DESIGNS
m = Memory("mark and route",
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

**The forecast.** Others published what 14 memories answered about 150 facts that had changed (StaleBench). What follows holds for undated lists and questions about the present; with the year printed beside the facts, the changes were too small to test the cost model, and its error was about that of predicting no change. From counted error rates, and from what outdated and missing notes cost the reader on other facts, the cost model foretells how much each memory gains over showing all notes:

| mean error in points, names in the printed notes | the cost model | its first term alone | mean change of the other memories | "nothing changes" |
|---|---|---|---|---|
| full names | 2.7 | 2.7 | 13.9 | 24.9 |
| short forms | 9.4 | 6.0 | 16.0 | 22.0 |

The first term is what a hidden outdated note wins back. With short forms it came closer by itself, though not clearly. The second one, the price of a current note that is lost, counts for designs that lose it often: one of ours did so in up to 90 percent of the questions about the present.

In our own runs, choosing a design by the cost model did no better than trying each design on labelled questions at the same number of answers; the two did about as well. Where notes are hidden or marked on arrival, the model was not reliably better than predicting no change for questions about the present. On the published answers of StaleBench, in a count made afterwards, its choice lost less than the choice by measured accuracy at an equal number of answers, though not clearly with all facts of a half.

**Marks against hiding.** Two models with open weights, Qwen3-8B and phi-4, answered 923 questions each from dated notes of three sources, 330 of them about the past. We asked only questions whose needed note stood in the list before anything was hidden. Hiding at once changed the answers about the present by about one point at most and wiped out nearly every right answer about the past. Marks that a plain rule switches off when a question names a date were 3 to 15 points better, at 22 percent of questions about the past. After correcting for six comparisons this stays above zero in five of the six cases. All of the gain comes from past questions that we wrote or derived with a date. The rule finds none of the 52 past questions of ValidMem's authors, and there its marks do no better than hiding at once (rightly answered out of these 52: Qwen3-8B 5 and phi-4 6; with the model as router 33 and 37; with all notes shown 38 each). Still, on these questions no way of hiding was clearly better than a list with every note. In the cost model, while the needed note stands in the list, hiding can win back only what an outdated note costs the reader, and these two readers lose only a few points to one.

**A hidden note makes room.** If a memory shows ten notes and hides an outdated one, the next in rank moves up, and that can be the one that the question needs. We counted this afterwards, without a reading model, on the questions that had been left out (run MEM-53). On Memora hiding the outdated notes would bring the needed one into view for 8 of 150 questions about the present, on the other two sources for none. Suppose the test found all outdated notes there and the models answered these questions as well as the others: marks with the plain rule would then gain 4 points on showing everything with Qwen3-8B (95 percent interval 1 to 8) and 2 with phi-4 (-2 to 7). One of the 8 is a near tie, and without it the first interval includes zero as well. No model has read these lists, and the cost model leaves the effect out. **A longer list does the same and hides nothing:** with twelve notes in place of ten, the same 8 questions have their note in view.

**Ahead on average: hide nothing and print the mark.** With all notes in order of time and `(replaced on DATE)` behind each marked one, the answers were, at 22 percent of questions about the past, 1 to 12 points better than with the bare notes, beyond chance in three of the six cases by the 95 percent intervals, and in one after correcting for the six comparisons. [TEM](https://arxiv.org/abs/2610.21900) and A-TMA mark replaced notes, too, without the date. In this package it is `Memory("print marks")`. The cost model has no forecast for it.

<p align="center"><img src="results_eskir/figures/eager.png" width="520" alt="Accuracy against hiding at once for Qwen3-8B and phi-4 on three sources of questions, in points with 95 percent intervals, at 22 percent of questions about the past. Marks set on arrival gain 3 to 15 points with a plain rule as router. A test that waits for the question loses 58 and 64 points on one source. Showing all notes gains 3 to 16 points, and printing the marks 11 to 19."></p>

All tables: [`results_eskir/tables/tables.md`](results_eskir/tables/tables.md).

## Where it does not help

* **Outdated notes do no harm.** Measure the loss *b* of your reading model first, on lists as your memory will show them. If it is near zero, show all notes in order of time, in a list that is long enough for the needed one; there is nothing to choose. That was so for two readers of the published answers with years printed beside short facts: they lost only 3 and 1 points to an outdated note, and 96 and 95 to a missing current one. Other readers and lists lost more to an outdated note. Qwen3-8B and phi-4 lost only a few points to an outdated note while dated notes stood in order of time. With the losses of our own questions the cost model then says show all for nearly every mix of questions. With losses from other lists it advised hiding by a plain rule in four of six cases, at 22 percent of questions about the past, and accuracy hardly changed.
* **The needed note is not in the list.** The cost model counts needed notes that hiding takes away, not those that move up into the free place. If your lists often miss the needed note, make them longer before you hide anything.
* **Losses from other lists can promise too little.** In our runs only Qwen3 with 1.7 billion parameters, our smallest model, gained clearly by hiding, on one of three sources. Losses that we had measured on other lists allowed it a gain of 10 points at most, and closing at once gained 20.
* **The order of the notes counts, too.** On 135 histories of real facts with the same dated notes shuffled, Qwen3-8B, the one model tried, missed 23 points more of the questions about the present (95 percent interval 14 to 32); without dates, but in order, it missed 4 points more. We added this run once we had seen the main results, and [its plan](study/plans/PLAN_MEM52.md) was written before it started. `Memory.ask` returns the oldest note first.
* **With our two larger models the choice of a design did not beat showing all.** Averaged over all mixes of questions, the cost model's choice lost 0.13 points against the best design and always showing all notes 0.02 (with losses from other lists, among the designs without plain rules or printed marks).
* **Many questions concern the past.** A memory that hides notes on arrival then loses more than it gains, whatever its test is worth.
* **Marking needs something that recognises a question about the past.** On histories of real facts the two small models, Qwen3 with 1.7 and 4 billion parameters, took every such question for a present one, and their marks were worth no more than hiding. Qwen3-8B still did so with 78 of 100, phi-4 with 1. The plain rule made no error there, but our questions name a date: in LongMemEval a rule that looks for dates found none of 17, and it finds none of the 52 of ValidMem's authors. We chose the rules after the answers of the small models and before the larger ones had read a question.
* **A test that waits for the question can do far worse.** On one set of dialogues (Memora) it ended 62 and 73 points below marks set on arrival. At that moment later notes stand beside the right one, and 90 and 81 percent of the questions about the present lost the note that they needed. Timing is not all that sets the two apart. The later test is shown what was asked, and its instructions forbid calling the old note outdated where that concerns the past or a change, or calls for the two notes together.
* **A small model hardly uses the dates of long notes.** We exchanged the two dates in 64 pairs of notes from real dialogues and left everything else in place. The smallest Qwen3 then gave the same answer word for word 53 times.
* **Single memories can miss the forecast by far.** For Mem0 2.0.11 with short names the model foretold a change of -7.7 points, and +15.1 were measured.
* **Our test has two models and three sources.** Small models of ours had opened these sources before. What was fixed ahead of the run, and what was known by then, stands in [`PLAN_SEALED_AMENDMENT_3.md`](study/plans/PLAN_SEALED_AMENDMENT_3.md).
* The rates have to be counted on questions like those of the later use, and the losses belong to one reading model and one way of printing the notes.

## Notebooks for Google Colab

[`Eskir_Quickstart.ipynb`](Eskir_Quickstart.ipynb) shows the threshold and the choice of a design in half a minute. [`Eskir_Benchmarks.ipynb`](Eskir_Benchmarks.ipynb) repeats our measurements: it fetches the public answers of other groups, runs the cost model on them, and compares each main number, one line each, PASS or FAIL. A processor is enough for both, and no sign-in to any service is needed.

## Reproducing the experiments

### Hardware

| part | machine | time |
|---|---|---|
| package, verification, tables, figures | any computer with two processors | minutes |
| cost model on published answers, counts on TempReason | the same, 200 MB of public files | minutes |
| all runs but one | Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13 | 18 hours together |
| the two larger models (Qwen3-8B, phi-4) | graphics processor NVIDIA A100, 80 GB | 33 minutes |

Only the last row needs a graphics processor. The other runs read Qwen3 files that a processor can hold: 1.7 and 4 billion parameters, and for the run on the order of notes 8 billion, packed into 4 bits each.

### 1. Set-up and verification

```bash
git clone https://github.com/ilkimaydar/Eskir && cd Eskir
pip install ".[dev]"
# every statement behind the cost model, counted on random cases in exact fractions
python verify_eskir_theory.py
# modules, stored predictions, unit tests, recount of the printed numbers, tables, figures
python verify_eskir_harness.py
```

### 2. The runs

[`results_eskir/runs.md`](results_eskir/runs.md) is the table of the 19 runs with their commands and minutes, 18.3 hours together. `python run_eskir_benchmarks.py --run NAME` starts one inside [`study/`](study), the complete archive of the experiments.

### 3. Tables and figures from the stored results

```bash
python export_eskir_tables.py       # results_eskir/tables/tables.md
python plot_eskir_figures.py        # results_eskir/figures/*.pdf and *.png
```

## Counts made after the runs

These counts use stored answers only; no language model runs. They were added once the main results were known, so they are exploratory. [`PLAN_UPG_MEM.md`](study/plans/PLAN_UPG_MEM.md) and [`PLAN_REF2_MEM.md`](study/plans/PLAN_REF2_MEM.md) are cleaned copies of the plans that fixed the measures before the counts were made; the choice by accuracy on a calibration sample has no plan file.

| program in `study/src/evaluation/` | what it computes | stored result in `study/results/paper/` |
|---|---|---|
| `upg_analyses.py` | errors of the tests and routers; choice by the cost model against choice by accuracy at an equal number of answers; sign-flip tests with Holm's correction; gains by share of past questions; losses carried from one source to another; what each part of a design adds; running time from the stored timings | `upg.json`, `upg_*.csv` |
| `upg_second.py` | second count of the errors of tests and routers, of the compared gains and of eight of the nine parts (point values), and of the running time | compares, writes nothing |
| `upg_test_kinds.py` | the marks of the test by kind of question (added after the pooled counts were seen) | `upg_test_kinds.json`, `upg_test.csv` |
| `upg_units.py` | one row per subject, case or person behind each sign-flip test | `upg_sign_units.csv` |
| `ref2_counts.py` | who wrote the past questions; designs against showing all notes; error of the cost model by kind of question; a ceiling of what hiding can gain; the choice on StaleBench at an equal number of answers | `ref2.json` |
| `ref2_second.py` | second count of point values (authorship, comparisons, errors of the cost model, ceiling, StaleBench choice), with its own loader and random draws | `ref2_second.json` |
| `pick.py`, `second_pick.py` | choice of a design by its accuracy on a calibration sample, and a second count | `pick.json` |
| `later_tables.py` | lays out the counts as tables | `upg_tab_*.csv`, `ref2_tab_*.csv` |
| `later_numbers.py` | the numbers of the manuscript that rest on these counts, each with its file | `printed_numbers_later.csv` |

They need numpy and a processor; `upg_analyses.py` takes about three minutes on two processors, the others seconds to a minute. The two `ref2` programs also need the published answers of StaleBench (52 MB), which `fetch_public.py` takes from their own address. To run all of them into new folders:

```bash
cd study
E=src/evaluation; P=results/paper; S=public/stalebench
python3 src/fetch_public.py public stalebench
python3 -B $E/upg_analyses.py out/later
python3 -B $E/upg_second.py out/later
python3 -B $E/upg_test_kinds.py out/later
python3 -B $E/upg_units.py out/later
python3 -B $E/ref2_counts.py out/later $S        # reads router.json, upg.json and upg_test_kinds.json in results/paper
python3 -B $E/ref2_second.py out/later $S
python3 -B $E/pick.py out/later
python3 -B $E/second_pick.py $P/large_rows.csv $P/large.json
python3 -B $E/later_tables.py out/later out/later
python3 -B $E/later_numbers.py out/later out/later
```

The counts rest on the answers that the run MEM-51 stored. Making new answers needs the two models and a graphics processor (`study/src/reading_large/run.sh`). In two stored files on ValidMem an invented e-mail address of the test set is masked in the answers; no count depends on it.

## Results in this repository

* [`results_eskir/tables/`](results_eskir/tables): the numbers behind our tables and figures as CSV, `tables.json` (how each table is printed), `tables.md`.
* [`results_eskir/figures/`](results_eskir/figures): our figures.
* [`study/results/`](study/results): what every run wrote, one row per question where a model answered (not only means), with [`study/results/paper/printed_numbers.csv`](study/results/paper/printed_numbers.csv), which names the file behind each number that we give; [`printed_numbers_later.csv`](study/results/paper/printed_numbers_later.csv) does the same for the counts made after the runs.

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

Programs: [MIT](LICENSE). Texts, plans, figures and results: [CC BY 4.0](LICENSE-TEXTS.md). [`THIRD_PARTY.md`](THIRD_PARTY.md) names the parts that follow the work of others. No whole data set of others is contained, and [`THIRD_PARTY.md`](THIRD_PARTY.md) also names the result files that hold parts of one; [`study/DATA_SOURCES.md`](study/DATA_SOURCES.md) names address, version, checksum and licence of each, and the programs stop if a file is missing or differs.

## How it was made

Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
