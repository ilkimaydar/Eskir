# Parts that follow the work of others
No whole data set of others lies in this repository; `study/DATA_SOURCES.md` lists the public sources with their licences. Some files hold parts of them, because a run asked questions about them; the last rows name these files.

| part | source | licence |
|---|---|---|
| `study/src/published/stale_lists.py` | rules rewritten after `stalebench/policies.py`, github.com/thenexuslab/stalebench-release, commit 724fccc1ec4c | Apache-2.0 |
| prompts in `study/src/reading/memeval/prompts/` and `study/src/published_rules/memeval/prompts/` | LongMemEval, Graphiti, Mem0, memory-conflict-resolution, MemFSM, Fortunate Recall; repository and commit of each stand in the file `SOURCES.md` beside them | MIT, Apache-2.0, CC BY 4.0, as named there |
| counts from Wikidata in `study/results/facts/` | Wikidata | CC0 1.0 |
| histories of persons and offices: `study/results/reading/MEM-S1`, `MEM-S4`, `MEM-R1`, `MEM-52a`, `MEM-52b`, `MEM-51/*_histories`, `study/src/reading_order/questions.json` and `answers_mem51.json` | facts of TempReason (Q. Tan, H. T. Ng and L. Bing, 2023, itself made from Wikidata), revision 1646dea364ac; we chose them, put them in order and asked about them | CC BY-SA 3.0, which holds for these files as well |
| identifiers of the subjects, cases and persons in `study/results/paper/upg_sign_units.csv` | TempReason, ValidMem and Memora, as in the rows around this one | as there |
| questions and answers on ValidMem: `study/results/reading/MEM-S2`, `MEM-28v*`, `MEM-R1`, `MEM-51/*_validmem` | ValidMem of MemFSM, github.com/zhoushuo119-creator/MemFSM, commit 4bf195721890 | CC BY 4.0 |
| questions and answers on Memora: `study/results/reading/MEM-S3a`, `MEM-S3b`, `MEM-R1`, `MEM-51/*_memora` | github.com/geniesinc/Memora, commit a6493188efc8 | Apache-2.0 |

The MIT and Apache-2.0 licences ask that their notices go with the copied parts: see the repositories named above for the full texts.
