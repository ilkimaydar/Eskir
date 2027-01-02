# The experiments behind Eskir: programs, data sources, results

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation. Contact: ilkim.aydar@udc.edu

**What we asked.** An assistant built on a language model keeps notes about its user. A new note ("she works at Bolt") can outdate an old one ("she works at Acme"). Should the memory hide the old note at once, or keep it and decide when a question comes? We answer with a small cost model: a rule that hides old notes gains on questions about the present and loses on questions about the past, and both can be counted beforehand. We count how often old facts still hold (Wikidata), we test the cost model on answers that others published, and we compare the designs with open models of 1.7 to 14 billion parameters.

## Start here
The notebook `Eskir_Benchmarks.ipynb` at the top of the repository repeats the main measurements and says PASS or FAIL for each number.

## Folders
| folder | content |
|---|---|
| `src/reading/` | the runs with a reading model: `run_facts.py` (histories made from Wikidata facts), `run_dialogues.py` (ValidMem, Memora, LongMemEval), `run_twins.py` (exchanged dates), `run_pairs.py` (facts that go on), `router_date.py` with `router_questions.py` (the router once more, with the day of asking in its prompt), `list_room.py` (no model: the candidate lists of all drawn questions, also of those that the runs left out); the shared modules `memeval/` (questions, prompts, engines, scoring) and `qtime/` (designs, tests of note pairs, cost model); `loaders.py` fetches and checks every data set |
| `src/reading_large/` | the run with two larger models on a graphics processor: `run.sh` starts it, `gpu_main.py` runs the steps, `code/` holds the nine files that are new or changed against `src/reading/` (engine, prompts with the day of asking, rules in place of a router, printed marks); all other modules are those of `src/reading/`, byte for byte |
| `src/reading_order/` | the run on dates and places: `order_read.py` reads every question with its notes in order of time, shuffled, and without dates (`order_lists.py`), `order_eval.py` compares; `questions.json` holds the questions, made from TempReason; the other modules are those of `src/reading/` |
| `src/losses/` | what an outdated and what a missing note cost a small model: `measure_losses.py`, with the modules as they were at that time; `threshold_own.py` (the threshold that follows) |
| `src/facts/` | counts on Wikidata, TempReason, software versions and dialogues |
| `src/published/` | the cost model on answers that others published (StaleBench, MemFSM on ValidMem, Fortunate Recall, Izgorodin and Timoshina) |
| `src/evaluation/` | predicted against measured changes, regret, limits, from the stored answers: `final_own.py` runs `eval_cpu.py` and `numbers_main.py` without rounding in between; `own_dots.py` gives every single cell; `eval_s4.py` judges the run with the larger model by the rules that its plan fixed beforehand, and `eval_r1.py` the router with the day of asking (`second_count_r1.py` counts it again); `eval_51.py` judges the run with the two larger models by the rules of amendment 3, `second_count_51.py` counts what decides once more with lines of its own, and `large.py` gives the tables of this run; `order.py` does it for the run on dates and places; `count_room.py`, `second_count_53.py` and `third_count_53.py` count, each with lines of its own, which needed notes come into view once outdated ones are hidden, and `last.py` what they could add to the measured changes, beside a few other late counts; `router_rules.py` and `routers_without_model.py` hold two routers that need no model; `contrasts.py` counts differences between the designs that no table shows, `eager_lazy.py` the data of the figure that compares them; `twins.py` counts the run with exchanged dates (`results/reading/MEM-25a`); `intervals.py`, `revision.py`, `regret.py`, `threshold_published.py` and `need_once.py` give the intervals and the further counts that the text prints; `score_by_hand.py` compares the value match with a reading by hand |
| `src/evaluation/upg_*.py`, `ref2_*.py`, `pick.py`, `second_pick.py`, `later_*.py` | counts made after the runs, from the stored answers; what each computes and how to run them stands on the front page of the repository, their plans in `plans/PLAN_UPG_MEM.md` and `plans/PLAN_REF2_MEM.md` |
| `src/theory/` | a program that tests every statement behind the method on random small cases in exact fractions |
| `src/tables/recount.py` | counts the main numbers again from the stored rows, with code of its own |
| `src/fetch_public.py` | fetches the published answers with their checksums |
| `results/` | what the runs wrote; `results/paper/printed_numbers.csv` lists the numbers of the text with their files, `printed_numbers_later.csv` those of the counts made after the runs; `results/figures/` holds the data behind each figure |
| `plans/` | hypotheses, limits and settings that were fixed before the runs |
| `tests/` | unit tests, and a test that repeats known results |

`MANIFEST.tsv` lists every file with size and SHA-256. `PROVENANCE.tsv` gives for every program the SHA-256 of the file that ran, and says whether anything besides comments was changed for this archive. For the counts made after the runs it gives a SHA-256 only where the public file is the one that we used.

## Which file, which program
| numbers in | made by |
|---|---|
| `results/paper/case.json` | `src/reading/tr.py` (facts of TempReason) |
| `results/figures/designs.data.json` | drawing, no measurement |
| `results/paper/printed_numbers.csv` | `src/reading/qtime/sets.py`, `src/losses/measure_losses.py` |
| `results/paper/losses.csv` | `src/published/published_losses.py`, `src/losses/measure_losses.py` |
| `results/paper/figure_kinds.csv` | `src/facts/wd.py`, `official.py`, `unfiltered.py`, `need_two.py` |
| `results/paper/dots.csv` | `src/published/published_account.py`, `stale_readers.py`, `dots_f8.py`; our runs: `src/evaluation/own_dots.py` |
| `results/paper/error_table.csv` | `src/evaluation/large.py`, `final_own.py` |
| `results/paper/regret.csv` | `src/published/choice_halves.py`; our runs: `src/evaluation/final_own.py` |
| `results/paper/large_eager.csv` | `src/evaluation/large.py` |
| `results/figures/model.data.csv` | formula of the cost model with the losses in `results/paper/losses.csv` |
| `results/paper/question_adds.csv` | `src/reading/qtime/waiting.py` |
| `results/paper/check_losses.csv` | `src/losses/measure_losses.py`, `src/evaluation/final_own.py`, `revision.py` |
| `results/paper/check_rates.csv` | `src/evaluation/revision.py` |
| `results/paper/systems_records.csv` | `src/published/published_account_ids.py` |
| `results/paper/large_table.csv` | `src/reading_large/`, then `src/evaluation/eval_51.py`, `large.py` |
| `results/paper/large_differences.csv` | `src/evaluation/large.py` |
| `results/paper/large_rates.csv` | `src/evaluation/large.py` |
| `results/paper/room_table.csv` | `src/reading/list_room.py`, then `src/evaluation/count_room.py`, `last.py` |
| `results/paper/main_table.csv` | `src/reading/run_facts.py`, `run_dialogues.py`, then `src/evaluation/final_own.py` |
| `results/paper/contrast_table.csv` | `src/evaluation/contrasts.py` |
| `src/facts/kinds.json` | written by us |
| `results/paper/personal_table.csv` | `src/facts/make_table3.py` |
| `results/paper/closing_wikidata.csv` | `src/facts/wd.py`, `official.py`, `unfiltered.py` |
| `results/paper/two_values.csv` | `src/facts/make_table1c.py` |
| `results/paper/closing_tradeoff.csv` | `src/facts/unfiltered.py`, `make_table2c.py` |
| `results/paper/closing_questions.csv` | `src/facts/unfiltered.py`, `make_table2c.py` |
| `results/paper/systems_short.csv` | `src/published/published_account.py`, `exact_account.py` |
| `results/paper/systems_full.csv` | `src/published/published_account.py` |
| `results/paper/personal_kinds.csv` | `src/facts/make_table3.py` |
| `results/paper/published_rules.csv` | `src/published_rules/run_rules.py` |
| `results/paper/order_table.csv` | `src/reading_order/`, then `src/evaluation/order.py` |
| `results/paper/closing_alarms.csv` | `src/facts/alarms.py` |
| `results/paper/alarms_all.csv` | `src/facts/alarms.py` |
| `results/paper/upg*`, `ref2*`, `pick.json`, `printed_numbers_later.csv` | `src/evaluation/upg_*.py`, `ref2_*.py`, `pick.py`, `later_tables.py`, `later_numbers.py` (after the runs) |

## Runs, machine and time
Machine of all runs but one: Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13. The run MEM-51 used a graphics processor, an NVIDIA A100 with 80 GB, for 33 minutes; it is not in the sum below, nor are the five minutes of MEM-53, which came last and has no reading model. The file `result.json` of MEM-53 counts 7 questions about the present that hiding would serve, `count_room.py` counts 8: one is a near tie, whose needed note takes the last place of the list built again even with nothing hidden, while the runs had not shown it. Times are the minutes from the first to the last cell of the run. "Beside other jobs" means that other programs ran on the same machine, so these times are upper values.

| run | what | command | minutes | machine shared | result |
|---|---|---|---|---|---|
| MEM-33 | TempReason, tkbc archive, seats of the US Congress, software versions: does the old fact still hold | `cd src/facts; PYTHONPATH=../reading python3 run.py OUT` | 1.3 | beside other jobs | `results/facts/MEM-33` |
| MEM-35 | Wikidata: how often the old fact is still true when the new one begins (nine relations) | `cd src/facts; python3 wd.py OUT` | 73.7 | beside other jobs | `results/facts/MEM-35` |
| MEM-41 | the same from the service of Wikidata itself (head of state) | `cd src/facts; python3 official.py OUT` | 100.9 | beside other jobs | `results/facts/MEM-41` |
| MEM-38b | 81,888 dated questions about Wikidata, with every rule of closing | `cd src/facts; PYTHONPATH=../reading python3 unfiltered.py OUT` | 62.5 | beside other jobs | `results/facts/MEM-38b` |
| MEM-31 | ordinary turns that a similarity rule closes, three sets of dialogues | `cd src/facts; PYTHONPATH=../reading python3 alarms.py OUT --jobs 6` | 13.0 | beside other jobs | `results/facts/MEM-31` |
| MEM-17f | lists of five memories of the seven rules of StaleBench | `cd src/published; python3 run_stale_lists.py lists.json` | 0.8 | beside other jobs | `results/published/MEM-17f` |
| MEM-18 | published rules on the histories of LongMemEval | `cd src/published_rules; python3 run_rules.py` | 294.6 | beside other jobs | `results/published/MEM-18` |
| MEM-01 | what an outdated and what a missing note cost Qwen3-1.7B, with a first part for Qwen3-4B (three runs when we measured; the program makes them in one) | `cd src/losses; python3 measure_losses.py qwen3-1.7b OUT` | 212.5 | alone | `results/losses` |
| MEM-53 | the candidate lists of all 745 drawn questions of ValidMem and Memora, also of those that the runs left out: which needed notes come into view once outdated ones are hidden (no reading model) | `cd src/reading; python3 list_room.py` | 5.3 | beside other jobs | `results/reading/MEM-53` |
| MEM-S1 | real histories: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | `cd src/reading; python3 run_facts.py qwen3-1.7b 8 26 1/4` | 27.0 | alone | `results/reading/MEM-S1` |
| MEM-S4 | real histories: tests, routes and answers of Qwen3-4B (GGUF file with 8 bits, llama.cpp on 8 threads) | `cd src/reading; python3 run_facts.py qwen3-4b 8 53 1/4 24,16,0 120,120` | 46.1 | alone | `results/reading/MEM-S4` |
| MEM-S2 | ValidMem: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | `cd src/reading; python3 run_dialogues.py validmem qwen3-1.7b 8 26 1/6 193,150,42 --plan $(cat PLAN_SEALED.md PLAN_SEALED_AMENDMENT_1.md | sha256sum | cut -c1-64)` | 17.9 | beside other jobs | `results/reading/MEM-S2` |
| MEM-S3a | Memora: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | `cd src/reading; python3 run_dialogues.py memora qwen3-1.7b 8 26 1/12 150,150,60 --plan $(cat PLAN_SEALED.md PLAN_SEALED_AMENDMENT_1.md | sha256sum | cut -c1-64)` | 19.2 | alone | `results/reading/MEM-S3a` |
| MEM-S3b | Memora: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | `cd src/reading; python3 run_dialogues.py memora qwen3-1.7b 8 26 2/12 150,150,60 --plan $(cat PLAN_SEALED.md PLAN_SEALED_AMENDMENT_1.md | sha256sum | cut -c1-64)` | 18.9 | alone | `results/reading/MEM-S3b` |
| MEM-25a | exchanged dates: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | `cd src/reading; python3 run_twins.py qwen3-1.7b 8 70 1/1` | 71.0 | alone | `results/reading/MEM-25a` |
| MEM-R1 | the router once more, with the day of asking in its prompt: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | `cd src/reading; python3 router_date.py 18.5` | 5.7 | alone | `results/reading/MEM-R1` |
| MEM-51 | two larger models, Qwen3-8B and phi-4 (16 bits, transformers, on a graphics processor NVIDIA A100 with 80 GB): losses, then tests, routes and answers for the real histories, ValidMem and Memora | `bash src/reading_large/run.sh out/large_run` | 33.0 | alone | `results/reading/MEM-51` |
| MEM-52a | do the dates count or the place in the list: the same dated notes in order of time, shuffled, and without dates, read by Qwen3-8B (GGUF file with 4 bits, llama.cpp on 8 threads), part 1 of 2 | `cd src/reading_order; PYTHONPATH=../reading python3 order_read.py 1/2 47` | 46.6 | beside other jobs | `results/reading/MEM-52a` |
| MEM-52b | do the dates count or the place in the list: the same dated notes in order of time, shuffled, and without dates, read by Qwen3-8B (GGUF file with 4 bits, llama.cpp on 8 threads), part 2 of 2 | `cd src/reading_order; PYTHONPATH=../reading python3 order_read.py 2/2 47` | 46.8 | beside other jobs | `results/reading/MEM-52b` |

Together about 17.6 hours. The runs with our own reading model that are in this archive: MEM-S1 (real histories), MEM-S4 (real histories), MEM-S2 (ValidMem), MEM-S3a (Memora), MEM-S3b (Memora), MEM-25a (exchanged dates), MEM-R1 (the router once more, with the day of asking in its prompt), MEM-51 (two larger models on a graphics processor, all three sets), MEM-52a (order of the notes), MEM-52b (order of the notes). The programs in `src/published/`, `src/evaluation/`, `src/theory/` and `src/tables/` need seconds to a few minutes each on two processors.

The counts made after the runs are repeated by the commands on the front page of the repository.

## Data
All data are public. Addresses, versions, sizes, SHA-256, licences and what may be passed on stand in `DATA_SOURCES.md` and `data_files.csv`. The programs fetch what they need from the official address and stop if a checksum differs. Wikidata is read live through its public query services, so counts made later differ a little from ours of December 2026; our counts per subject are stored.

## Repeat the small run (a few minutes)
```
pip install -r requirements.txt                              # exact versions of the runs, Python 3.11 or newer; else: pip install numpy scipy pytest hypothesis
python3 -m pytest -q tests                                   # unit tests, under a minute
python3 src/fetch_public.py public stalebench merge-accountability memfsm      # 66 MB
S=public/stalebench; mkdir -p out/pub2 out/pub3; export PYTHONPATH=src/reading
python3 src/published/published_account.py $S/results $S/release $S/stalebench/templama.py out/pub2      # published answers of fourteen memories
python3 src/published/exact_account.py $S/results $S/release $S/stalebench/templama.py out/pub2         # the same without rounding
python3 src/published/stale_readers.py results/published/MEM-17f/lists.json $S/release $S/stalebench/templama.py out/pub2/stale_readers.json
python3 src/published/published_validmem.py public/memfsm out/pub3
python3 src/losses/threshold_own.py qwen3-1.7b out/threshold.json                                       # threshold of the small model
python3 src/evaluation/score_by_hand.py results/reading/by_hand/ValidMem                                # value match against a reading by hand
R=results/reading; python3 src/evaluation/final_own.py out/final - real $R/MEM-S1 $R/MEM-S2 $R/MEM-S3a $R/MEM-S3b      # our own designs, error rates, choice and regret
python3 src/evaluation/final_own.py out/final_4b - real $R/MEM-S4; python3 src/evaluation/eval_s4.py out/final_4b/eval_s4.json $R/MEM-S4      # the larger model on 60 questions of the real histories
for f in intervals revision; do python3 src/evaluation/$f.py public/stalebench out/paper; done      # intervals and further counts, as in results/paper
for f in regret threshold_published; do python3 src/evaluation/$f.py public/merge-accountability out/paper; done; python3 src/evaluation/need_once.py out/paper; for f in contrasts twins eager_lazy; do python3 src/evaluation/$f.py out/paper; done
python3 src/evaluation/eval_r1.py $R/MEM-R1/result.json out/r1_report.json out/r1_numbers.json; python3 src/evaluation/second_count_r1.py      # the router with the day of asking, and a second count
python3 src/evaluation/eval_51.py $R/MEM-51 out/m51; python3 src/evaluation/second_count_51.py $R/MEM-51 out/m51/numbers.json; python3 src/evaluation/large.py out/large      # the two larger models, from their stored answers
python3 src/evaluation/order.py out/order                                                               # dates or places, from the stored answers
python3 src/evaluation/count_room.py $R/MEM-53 out/room; python3 src/evaluation/second_count_53.py $R/MEM-53 $R/MEM-51; python3 src/evaluation/third_count_53.py      # needed notes that hiding lets into the list, counted three times
python3 src/evaluation/last.py public/stalebench out/paper                                              # what they could add, and other late counts
python3 src/evaluation/routers_without_model.py public/merge-accountability out/paper                 # two routers without a model; fetches ValidMem and Memora (40 seconds)
python3 src/tables/recount.py --public public                # main numbers, PASS or FAIL
python3 src/theory/check_theory6.py                          # statements behind the method
```

## Repeat the full run
```
pip install -r requirements_full.txt
cd src/facts && PYTHONPATH=../reading python3 run.py out33                    # about a minute on 8 processors
python3 wd.py out35; python3 official.py out41; PYTHONPATH=../reading python3 unfiltered.py out38      # one to two hours each, mostly waiting for the public service
cd ../losses && python3 measure_losses.py qwen3-1.7b out                      # time: run MEM-01 in the table
cd ../reading && python3 run_facts.py qwen3-1.7b 8 90 1/1                     # MODEL BITS MINUTES PART/PARTS
H=$(cat PLAN_SEALED.md PLAN_SEALED_AMENDMENT_1.md | sha256sum | cut -c1-64)
python3 run_dialogues.py validmem qwen3-1.7b 8 26 1/6 193,150,42 --plan $H    # parts 1 to 6; memora: parts 1 to 12 with 150,150,60
(cd ../..; bash src/reading_large/run.sh out/large_run)      # the two larger models: a graphics processor A100, about 33 minutes; writes out/large_run/out, the form of results/reading/MEM-51
cd ../evaluation && PYTHONPATH=../reading python3 final_own.py NEW_FOLDER - real FOLDER [FOLDER ...]      # one folder per run
```
The programs with a model install the ready-made build of llama.cpp 0.3.38 from its release page and fetch the maker's model files from Hugging Face without a login. A run stops by itself when its minutes are over and reports the questions that it has finished.

## Limits
- The reading by hand of `results/reading/by_hand/` was done by the AI system that also wrote the programs, without sight of the marks. For Memora the first labels (`labels_first.tsv`) called eight answers "I don't know." undecided (U); by the definition of the labels they name neither value (N), and `labels.tsv` has them so.
- The answers of a language model can differ on another processor or with another build of llama.cpp. The stored answers are those of the manuscript.
- `src/published/choice_halves.py` and `published_states.py` read the answers of our own small models from the executed notebooks of the runs, which are not part of this archive; without them the first repeats its part on the published answers of gpt-4o. The results of both are stored.
- The rules of eight published systems (run MEM-18) are rebuilt after their code or papers and run on stored facts of one system; they are not the systems themselves. `src/published_rules/memeval/prompts/SOURCES.md` names repository, commit and licence of every prompt that was taken over.
- ValidMem and Memora were kept closed until designs, prompts and predictions were fixed. `run_dialogues.py` therefore asks for the SHA-256 of the plan that lies beside it.

## Licence
Programs: MIT. Texts, plans and results: CC BY 4.0. See the front page of the repository; the data keep the licences of their owners.

## How this archive was made
Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
