# PLAN UPG: analyses of stored answers (written before any of them was run)

*This is a cleaned copy of the plan written before these analyses were run: names of working sessions and paths of our machine are replaced. The hypotheses, measures and criteria are as written. What changed after it was fixed stands at the end.*

Written 2027-01-01. No language model runs. Nothing here is blind: the answers of the run MEM-51
are known and their main values are printed in the paper. What is fixed here, before the counts below, is the counts, the
measures, the statistics and what would speak against a sentence of the paper.

## Data
Stored answers and tests of run MEM-51 (Qwen3-8B, phi-4; real histories, ValidMem, Memora), folder
results/reading/MEM-51. Checksums of every file: MANIFEST.tsv (in two files of ValidMem an invented e-mail address of the
test set is masked in the answers). Loaders and point estimates: src/evaluation/eval_51.py.
Measure as in the paper: change in right answers, points per question about a changed pair; share of past questions
17/78 unless a grid of 21 shares (0 to 1) is named. Intervals: 95 percent, bootstrap over the unit of the data
(subjects, cases, persons). Seed 20270101.

## UPG-1 Components
(a) Test: on ValidMem and Memora, among tested candidates, share of labelled outdated notes marked (found) and share of
labelled needed notes marked (false), at both moments, cut 0 as fixed in the runs. (b) Router: share of present questions
read as past (r1), of past read as present (r2), model with the day and date rule. (c) Check of the sufficient condition
of the supplement's router proposition: if share of past >= r1 b / (r1 b + (1-r2) c), then marks with that router do not
fall below closing at once. b and c are the development losses of the model.
Against the paper: in a cell where the condition holds, marks minus closing has its interval wholly below zero.

## UPG-2 Choosing a design at equal budget
Question: with n labelled questions, does choice by the cost model lose less than choice by accuracy on the same sample?
Designs (primary): show all, close at once, mark and route (model with day), mark and route (date rule), test when asked,
test and route (model with day), test and route (date rule). Secondary: the first, second, third, fifth and sixth only (the
pool of the paper's own regret).
Selector "sample accuracy": highest share right on the n questions, ties to the earlier design in the list above.
Selector "cost model": highest G of Eq. (3); b from present questions (right with outdated notes hidden by labels minus
right with all, on lists that change), c from past questions (right with all minus right with every older note closed),
c1 and c0 = accuracy with all notes (a list without the needed note is taken as wrong, as in the paper's split of the
error); rates p1 to p4 from the marks on the same n questions; a loss below zero counts as zero.
Budget: reading-model answers. Sample accuracy needs the distinct lists of the candidate designs; the cost model needs at
most two distinct lists per question. Both are counted from the stored list keys.
Protocol: units (subjects, cases, persons) split at random into a calibration half and a scoring half; n questions drawn
from the calibration half, stratified by the kind of question in the shares of the set; regret is computed on the scoring
half against its best design of the pool; n in {12, 24, 48, 96, all of the half}; 4000 splits per case; headline = mean over
the six cases and over the 21 shares, also at 17/78. Interval: 200 bootstraps of units, 100 splits each, paired difference.
Second reading of the cost model: rates from all questions of the calibration half (labels, no answers), losses from n.
Supports "cheaper": at an equal number of answers (the cost model's answers at n=48 and n=96 against sample accuracy
interpolated at the same number) the difference cost model minus sample accuracy lies below zero at both.
Against: above zero at both. Anything else is "no clear difference" and is printed as such.

## UPG-3 Multiplicity and what is ruled out
Families of six cases each: (F1) marks with date rule minus closing; (F2) marks with model router minus closing;
(F3) printed marks minus show all; (F4) marks with date rule minus show all; (F5) test and route with date rule minus show
all. Two-sided p from a sign-flip test over units (100000 draws) of the weighted change; Holm at 0.05 inside each family.
For F4 and for "by labels" minus show all, the upper end of the 95 percent interval is the largest gain of hiding the data
leave open. Against the paper: a sentence that says "clearly" for a case that fails Holm gets the words "before
correction", and "never clearly beats showing all" is qualified with the largest upper end.

## UPG-4 Share of past questions
Gain of every design of Table S8 over show all on the 21 shares, measured and predicted (development losses), and the
regret of the cost model's choice by share. Descriptive; no criterion.

## UPG-5 Transfer of losses
Mean absolute error of the prediction (points, cells design x kind) on each set with losses from (i) the development sets,
(ii) the own losses of each of the three sets, against predicting no change. Descriptive.

## UPG-6 Ablation of components
Paired differences pooled over the six cases (equal weight), with intervals: test when asked minus on arrival (both with
the date rule, and both without router); date rule, model router, told, each minus no router (marks on arrival); printed
marks minus hiding by the date rule; list of kinds minus every kind (real histories only). Descriptive.

## UPG-7 Running cost
Seconds per test and per comparison from the stored result files of both larger models, calls per note and per question by
design, and the number of stored notes per question at which testing when asked becomes cheaper than testing on arrival.
Descriptive.

## Reporting
Every count is printed, whatever it shows. A result that weakens a sentence narrows that sentence.
Programs: src/evaluation/upg_analyses.py (all counts) and src/evaluation/upg_second.py (second count of the headline values, own loader).

## Changes after the plan was fixed
- UPG-2: sample sizes 4 and 8 were added so that the sample-accuracy curve can be read at the cost model's number of answers (interpolation points only; the criterion is unchanged).
- UPG-1(a): after the pooled counts were seen, the marks were also split by the kind of question (upg_test_kinds.py), because the needed note of a past question is an older note that the newer one does replace.
