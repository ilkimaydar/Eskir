# Data sources of our experiments
No raw data lie in this archive. Every program fetches its data from the address below, at the version that is named, and compares the SHA-256; the complete list of files with sizes and checksums is `data_files.csv`. Licences are quoted as they stand on the page or in the repository of the source; read on 23 and 24 December 2026.

| set | address and version | used for | bytes | licence as printed at the source | may it be passed on |
|---|---|---|---|---|---|
| TempReason, L2 (train, validation, test) | https://huggingface.co/datasets/tonytan48/TempReason, commit 1646dea364ac | real histories, counts, running case | 165,556,775 + 58,620,501 + 67,471,020 | CC BY-SA 3.0 | yes, under the same licence and with the source named; not included |
| LongMemEval-S, cleaned | https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned, commit 98d7416c24c7 | losses, kinds of facts, published rules | 277,383,467 | MIT | yes; not included |
| LongMemEval, oracle file | https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned, commit 98d7416c24c7 | tests without a model | 15,388,478 | MIT | yes; not included |
| BEAM (100K, 500K, 1M) | https://huggingface.co/datasets/Mohammadta/BEAM, commit 3205395e897e | losses, kinds of facts | 5,429,768 + 33,956,263 + 66,156,374 | CC BY-SA 4.0 | yes, under the same licence; not included |
| ValidMem | https://github.com/zhoushuo119-creator/MemFSM/4bf195721890f1a3d4e31a5631838963586cdb08/data/validmem/validmem.json | test set | 771,395 | CC BY 4.0 | yes, with the source named; not included |
| Memora | https://github.com/geniesinc/Memora, commit a6493188efc8 | test set | built on demand | Apache-2.0 | yes; not included |
| RUMBA, English | https://huggingface.co/datasets/ai-forever/RUMBA, commit d0480d86d4ef | kinds of facts, similarity rule | 538,820,093 | MIT | yes; not included |
| MemBench, knowledge update | https://github.com/import-myself/Membench/7989435ac98ba2de0dededef74e4e02498db8baa/MemData/FirstAgent/knowledge_update.json | kinds of facts | 69,972,511 | MIT (badge only, no licence file) | unclear: the page shows an MIT badge but holds no licence file; not included |
| LoCoMo | https://github.com/snap-research/locomo/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json | similarity rule | 2,805,274 | CC BY-NC 4.0 | only for non-commercial use; not included |
| tkbc archive, Wikidata part | https://dl.fbaipublicfiles.com/tkbc/data.tar.gz | check of the counts with exact dates | 76,446,428 | CC BY-NC (code repository facebookresearch/tkbc); facts from Wikidata | only for non-commercial use; not included |
| Members of the United States Congress | https://github.com/unitedstates/congress-legislators/e8dfb02567d57572de695f6b400740139d6deeb2/legislators-historical.json | check of the counts with a complete register | 13,485,560 + 1,469,113 | CC0 1.0 | yes; not included |
| stalebench: 15 files | https://github.com/thenexuslab/stalebench-release, commit 724fccc1ec4c | cost model on published memories | 52,149,363 | CC0 1.0 (data), Apache-2.0 (code) | yes, with the source named; not included, `src/fetch_public.py` gets them |
| merge-accountability: 3 files | https://github.com/mnemoverse/merge-accountability, commit 7f575c179906 | threshold and regret of gpt-4o | 55,230 | Apache-2.0 | yes, with the source named; not included, `src/fetch_public.py` gets them |
| obsolete-facts: 2 files | https://github.com/oleeviyababu/Memory_Conflict, commit d15df5d2fb78 | published losses of two models | 284,552 | none printed (no licence file, nothing in the README; read on 24 December 2026) | no: without a licence nobody may pass the files on; not included, `src/fetch_public.py` reads them from their own address |
| post-graph-rag: 2 files | https://github.com/crajah/post-graph-rag, commit 27cc51ebffb8 | value match against a panel of three judges | 6,324,248 | Apache-2.0 | yes, with the source named; not included, `src/fetch_public.py` gets them |
| memfsm: 81 files | https://github.com/zhoushuo119-creator/MemFSM, commit 4bf195721890 | cost model on published verdicts | 10,582,773 | Apache-2.0 (code and results), CC BY 4.0 (ValidMem) | yes, with the source named; not included, `src/fetch_public.py` gets them |
| Fortunate Recall, archive of runs | https://zenodo.org/records/20067778, `anon` archive read by byte ranges | published lists, stores and answers | read in parts | CC BY 4.0 | yes, with the source named; not included |
| Wikidata | https://qlever.dev/api/wikidata and https://query.wikidata.org, December 2026 | share of old facts that still hold, dated questions | live service | CC0 1.0 | yes; `results/facts/MEM-35`, `MEM-41` and `MEM-38b` hold our counts and one row per question |
| endoflife.date | https://github.com/endoflife-date/endoflife.date, archive read by `src/facts/run.py` | versions of software that are still supported | built on demand | MIT | yes; not included |

## Models
| model | address, revision | used for | licence |
|---|---|---|---|
| Qwen3-1.7B, 8 bits | https://huggingface.co/Qwen/Qwen3-1.7B-GGUF, 90862c4b9d27 | tests, routes, answers | Apache-2.0 |
| Qwen3-4B, 8 bits | https://huggingface.co/Qwen/Qwen3-4B-GGUF, bc640142c66e | tests, routes, answers | Apache-2.0 |
| Qwen3-8B, 16 bits | https://huggingface.co/Qwen/Qwen3-8B, b968826d9c46 | tests, routes, answers of the run MEM-51 | Apache-2.0 |
| phi-4, 16 bits | https://huggingface.co/microsoft/phi-4, 2db69c1c3e91 | the same | MIT |
| all-MiniLM-L6-v2, 8 bits | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2, 1110a243fdf4 | similarity of notes | Apache-2.0 |

## What we made from the data and pass on
Counts, verdicts, and short answers of the reading models, with the identifiers of the questions but without their texts; for the 282 answers that were read by hand also our labels (`results/reading/by_hand/`). The rows of `results/facts/MEM-38b/questions.tsv.gz` come from Wikidata (CC0). The labels in `src/facts/labels/` are ours and name questions by their identifiers.
