# Addendum 2 to the plan of the kinds (the data step, 2026-12-24T01:09:38Z): the one job that reads half B of TempReason
Written before half B is read. The choices are those of addendum 1 (safe relations, finer kinds, order of the sweeps); here only the counts are fixed. Code: job33/run.py sha256 c75028ac6f6326d4f145d721a5073ed28992324fb90e1274673a29cc8f0de57a; job33/tr.py sha256 5355029b75b95d188c7045138f87c76fa4dedc17188da1cd0bb3cf6b981fe9af (the same as in addendum 1); loaders.py b637efbbbd763640.

**What half A showed (exploratory).** Closing every kind shows an outdated fact in 6.7 percent of the questions and hides the fact that the question was made from in 2.4 percent; closing the seven safe relations only shows an outdated fact in 48 percent; the finer kinds up to 15 percent error in about 17. Waiting some months before closing loses as much as closing at random.

**Table 2 on half B, per relation and over all.** Policies: K keep everything, C close every kind, S the seven safe relations, S5 with employer, F3, F5, F15 finer kinds, W the relations that the editors of Wikidata declare single-valued today (asked in the job; if the service does not answer, W is left out). Measures of the plan (right, all right, outdated shown, clean) and one added after half A was seen: *loses its own fact*, the fact from which the question was made (question n belongs to fact n in time order; questions for which this does not hold are left out of this measure).

**Main comparison for the finer kinds.** Three sweeps: the relations and the finer kinds, each closed one after the other in ascending order of their error on half A, and waiting (close every kind once the newer fact is more than 0, 1, 3, ... 240 months old). Compared is the share of questions that lose their own fact where 20 percent, and where 30 percent, of the questions still show an outdated fact, by straight lines between neighbouring steps; closing the same share at random is the line from K to C. Difference finer minus relation, paired, 10,000 resamples of subjects. **If its interval contains zero at 20 percent, the finer kinds are not better than the relation, and that is said first.**

**Closing by costs.** Per relation, freed / (freed + lost): questions freed of every outdated fact by closing against questions that lose their own fact, set against 0.75.

**Relation, size or wording (question a of the plan).** Rates of cells (relation; number of facts of the key 2, 3, 4-5, 6-9, 10 and more; both; finer kind; finer kind and size; relation and likeness of the two values; relation and number of facts begun so far) are learnt on half A with one pseudo-count of the coarser cell; reported is the share of the log loss of half B that each explains, with differences.

**Table 1, all subjects and both halves,** with intervals over subjects; the same if every January may stand for a bare year ("surely still true", "cannot tell"); counts of the filter (greatest number of facts of a key that do not overlap).

**Other sources in the same job, descriptive:** the tkbc archive without its unnamed relation 385 (subjects resampled, by year and between dates exact to the day, all keys and only those that would pass TempReason's filter); the seats of the US Congress as a register without gaps; "version V of product P is supported" (endoflife.date), the kind that the design review added, products resampled.

**A second run** is allowed only if a part stops with an error; it is then written down here which part and why.
