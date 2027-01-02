# PLAN REF2: counts made after a further critical reading inside the project (written before any of them was run)

*This is a cleaned copy of the plan written before these counts were run: names of working sessions, paths of our machine and references to internal notes are replaced. The measures and criteria are as written. What changed after it was fixed stands at the end.*

Written 2027-01-01. No language model runs. Nothing here is blind: the answers of run MEM-51 and of StaleBench are
known, the manuscript prints their main values, and the notes of that critical reading, which the writer of this plan had read, state several of the
numbers below. Every count here is therefore exploratory. What is fixed here, before the counts, is how they are made and what
would change a sentence of the manuscript.

## Data
As in PLAN_UPG_MEM.md (MEM-51 stored answers), loaders src/evaluation/eval_51.py
and src/evaluation/eval_cpu.py; StaleBench release files as fetched by src/fetch_public.py. Weights as in the manuscript: share of past
questions 17/78. Intervals 95 percent, bootstrap over the unit of the data. Calibration questions left out unless named.

## R1 Origin of the past questions
Per set: past questions written or derived by the study (cases.json "made") or written by the authors of the source; how many the
date rule takes for past; how many the model as router (prompt with the day) takes for present. For the past questions of ValidMem's
authors (calibration included): right answers with all notes, close at once, mark and route with the model as
router, printed marks, per model. Gain of date-rule marks over closing on all past questions of ValidMem (calibration included).
LongMemEval: date rule on the 17 past questions (stored result of the router rules).
Change the manuscript: state the origin where the date-rule gain is claimed; use these counts where they differ from those of the reading.

## R2 Comparisons with showing all notes
Six cases (3 sets x 2 models). Comparisons: close at once, mark and route (model), mark and route (date rule), printed marks, each
minus show all; printed marks minus mark and route (date rule). Interval as in the paper; sign-flip test over units, 100,000 draws,
Holm at 0.05 inside each family (as UPG-3). Mean over the six cases of every design's gain over show all.
Change the manuscript: "clearly ... after correction" only for counts that Holm keeps; "ahead on average" only if the mean says so.

## R3 Where the cost model errs
Cells set x model x design x kind of question, with the cell() of eval_cpu.py (losses of the development sets; own losses as a second
reading). Designs: close at once, close listed kinds, mark and route, mark listed kinds and route (on arrival), test when asked, test
and route (at the question); listed kinds on the real histories only; router = the model with the day, as in the H2 of the main runs. Groups:
kind of question x moment of the test. Per group: mean absolute measured change, mean absolute error, their ratio, mean signed error,
and the mean absolute parts "losses", "covariance" and "other changes" that cell() already returns.
Change the manuscript: if the ratio for present questions under designs that act on arrival is 1 or more, say that there the cost model
does not predict better than no change.

## R4 Small counts
Least share of past questions that the router condition asks for in its 12 cells; questions that compare designs and that give own
losses; b by labels on the compared present questions of Memora; shares of current and unrelated notes that the test marks;
stored notes per question below which testing on arrival is cheaper (tests at the question counted as actually run).

## R5 Left-out questions
No new count: the stored estimate (results/room_table.csv) is read again and compared with the figures of the reading.

## R6 StaleBench choice at an equal number of answers
As part 2 of src/evaluation/revision.py (45 ways, z facts, halves). Lower bound k of the distinct lists per fact: distinct tuples of the stored
retrieval measures over the 45 ways (different measures mean different lists), mean over z facts. The choice by measured accuracy gets
round(2n/k) facts for the cost model's n facts (the same number of answers, in its favour because k is a lower bound); n = 12, 24,
48 and the whole calibration half; 2,000 bootstraps of facts. Difference cost model minus measured accuracy.
"Cheaper" only if the interval lies below zero at n = 24 and 48; "against" if above zero at both; else "no clear difference".

## R7 Ceiling of hiding
Proof first: if answers depend on a list only through whether it shows the needed note and an outdated one, and a question without its
needed note is answered wrongly, then no design that hides notes gains more than (1 - pi) s, where s is the share of present
questions that are answered rightly without the outdated notes and wrongly with them. Count s per case from hiding by labels, print
(1 - pi) s beside (1 - pi) b and the gain of printed marks. Descriptive.

## Reporting
Every count is printed, whatever it shows. Programs: src/evaluation/ref2_counts.py, second count of the printed values with own
loading in src/evaluation/ref2_second.py.

## Changes after the plan was fixed
- R4: the number of tests that a memory would run at the question was not counted as planned, because the stored runs tested only labelled notes; the program gives only the upper value with 60 tests at the question, and the manuscript's sentence on running time was not changed on its basis.
- R6: the second program uses its own random draws, so its regrets differ from the first by at most 0.11 points; it repeats point values, not intervals.
- R2: marks with the model as router are clearly below showing all notes in four of six cases by the intervals and in three after Holm's correction, and the manuscript says three.
