# Plan of the held-back runs on a CPU, MEM-28v (ValidMem) and MEM-28m (Memora) (the design step, 2026-12-24T07:09Z)
Design: DESIGN.md version 5. Statements: THEORY.md version 6. No output of any method on the two sets exists before the hash; what was seen of them stands in SEALED_SETS.md. PLAN_FULL.md (for a GPU) is set aside; if a card comes later, larger models read the same questions with the designs and prompts of this plan, and the text says that the sets were open then.
**Known when this was written:** MEM-01r1, MEM-23, the rehearsal MEM-27r on LongMemEval (opened; 25 questions read), published answers on StaleBench, LongMemEval and Fortunate Recall. Nothing of ValidMem or Memora but their sizes.

## 1. Fields, filled by rules that were fixed before the runs that fill them
| Field | Rule and what it gave |
|---|---|
| file of the 4B model | MEM-23: Q4_K_M if it reads at least 1.6 times as fast as Q8_0 and at least 17 of 20 answers mean the same, otherwise Q8_0. Given: 1.52 to 1.56 and 18 of 20, so 8 bits |
| pair prompts | PLAN_MEM27r.md, point 2: one change if closing at once frees fewer than half of the present questions for both models. Given: 0.71 for the 1.7B model, so no change |
| numbers of questions | PLAN_MEM27r.md, point 3: at most 110 minutes per notebook. The same questions for both models. The rehearsal took 40 seconds per question without the naming of kinds; the lists here are shorter (12 and 21 tokens per note). Expected: 16 to 22 seconds (ValidMem), 25 to 40 (Memora, and up to 16 minutes per part for its 198,250 notes), 2.45 times as much for the 4B model (56.1 and 22.9 tokens per second, MEM-23). All questions of the design fit in the parts below |
| losses from other sets | MEM-01r1 and MEM-01s, dates shown, oldest first: b, c1 and c0 are the mean of LongMemEval and BEAM with equal weights, c comes from the past pairs of LongMemEval; never below 0. **The rule stands here, the numbers in plans/LOSSES_SEALED.txt**, one line per model with the SHA-256 of the result files, written before the job of that model is filed. Reason: MEM-01s of the 4B model comes back hours after that of the 1.7B model. The rule leaves nothing to choose, and every run prints its losses with time and SHA-256 before its first answer |

BITS qwen3-1.7b: 8
BITS qwen3-4b: 8
PAIR PROMPTS: as in MEM-27r
QUESTIONS validmem qwen3-1.7b: 193,150,42 2
QUESTIONS validmem qwen3-4b: 193,150,42 4
QUESTIONS memora qwen3-1.7b: 150,150,60 3
QUESTIONS memora qwen3-4b: 150,150,60 5

(QUESTIONS: present,past,other and the number of parts.)

## 2. The runs
**Order of the models.** Qwen3-1.7B first, because the manuscript needs one complete table early; Qwen3-4B later. Whatever the first model shows, nothing of the second one's runs changes: questions, prompts, designs, rates, rule for the losses and evaluation are fixed here for both.
Program run_dialogues.py. ValidMem: every case is a store of its own, two to five notes and 15 notes of other cases that share no content word with it. Memora: ten persons, exact numbers from the operation log; its past questions are ours. Notes: messages of the user. 30 candidates by all-MiniLM-L6-v2 (8 bits) and BM25, the first 20 may be hidden; ten notes or 1,500 tokens are shown with dates, oldest first. One model tests the pairs, routes the questions and answers them. Every new note is compared with its three nearest earlier ones, on arrival, or every candidate with its three nearest later ones, when asked; only labelled notes among the candidates are tested, on arrival at most their five most similar partners. "Yes" above "no" marks. Questions: drawn by hash, past questions of the source before ours, persons in turn. A question counts if the full list shows the needed note and, for a present question, an outdated one.
**Designs:** A close at once, B mark and route, C test when asked, D test and route; by labels: close for all, wait for present questions. **M and N** are lookups: the lists of A and C for questions that do not look back, all notes for those that do; the memory is told which these are. They count in no mean.
Order inside a run: tests; rates; first prediction with the losses from other sets; answers of a third of the questions; second prediction with the losses of this third; answers of the rest. Both predictions carry time and SHA-256. If a set is read in parts, every part stamps its own two predictions; for the tables the losses of the calibration thirds are pooled over the parts by their numbers of questions (eval_cpu.py, function pooled). No answer of a scored question enters a loss.
**Changed after the rehearsal, before any contact with the two sets:** (1) the naming of the kind of a fact and with it the designs E and F are left out: the 1.7B model named none of 187 marks, and the calls took a quarter of the time; personal kinds with several values are rare here (28 of 779 pairs). (2) Tests stop when the rest of the time is needed to read the questions that were tested; lengths and clock decide this, before any answer. (3) The time is counted from the start of the run. (4) M and N. MEM-27s rehearses this version with the 4B model on opened data; if it shows a fault of the program, the fault is repaired and this plan is hashed again before the sets are opened.
**Programs** (first 16 digits of SHA-256): run_dialogues.py 60e6e1e4dff8621c, lmcore.py 76747d626e8ffcfc, qtime/*.py joined in order of name bdb82a169494e6f2, memeval/*.py and its prompts joined in order of name f39e6d04457740f0, loaders.py b637efbbbd763640, eval_cpu.py 667612536e89e68e, numbers_main.py 197a802116e4d79c.

## 3. Hypotheses (evaluation: eval_cpu.py, written before any result; MEM-24 enters as the third set)
| | Decided by | Holds if |
|---|---|---|
| **H2 prediction** | mean absolute error over designs (A to D here, six on the real histories) x kinds of question x sets x models | at most half of the error of "nothing changes": (a) with losses from a third of the set's own questions, on the rest; (b) with losses from other sets, on all |
| H2, parts | the error of every cell split into losses, covariance and other changes (Statement 1); beside it how often a list changed and its state did not | no limit; expected: covariance at most 0 on present questions, because a test finds plain changes more easily |
| H3 choice | regret over 21 mixes, the design with the best prediction against the best measured one, losses of the calibration third | at most 1 point on average, and not above the regret of any design that is always taken. The seven mixes up to 30 percent of past questions are printed apart: on opened data always closing was better there (the baseline step, choice_halves.json: 0.6 to 1.3 points against 2.0 to 3.1, with 7 to 20 past questions for calibration; here it is up to 50) |
| H4 waiting, seeing | B minus the better of A and "show all"; D minus B; the same for M and N; at 22 percent of past questions | waiting: the interval is printed, nothing is claimed (power). Seeing: interval inside 5 points means that the test may be made on arrival |
| H5 limit | cut of 5 percent for B and D set on one held-back set, used on the other, questions read as present; for M and N questions that do not look back | loss at most 5 percent plus 1.645 standard errors |
Intervals: 2,000 (regret, H4) or 10,000 resamples of cases or persons. Always printed: every design, set and model, both predictions, answers that name both values, router errors, comparisons, seconds.
**Expected after the rehearsal, stated now:** the 1.7B model's router will be poor (it read 21 of 24 past questions as present), so B will hardly differ from A for this model. b with dates may be near 0; then the table is about what a hidden note costs.
**By hand:** 100 answers per set, drawn by hash, are read against the value match.

## 4. Not allowed after the hash
Another prompt, model, gate, number of tests, draw of questions or measure for these runs. A crash may be repaired and is logged in SEALED_SETS.md with its time. If time ends a run, whole questions in the fixed order count. All results are reported, also those that speak against us.
