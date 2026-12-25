# Our tables
Written by `export_eskir_tables.py` from the files in this folder.

**what a memory gains when it reads the question before it hides a note, in points** (`question_adds.csv`)

| Still holds (s) | Needed (q) | Question adds | Both add |
|---|---|---|---|
| 0.00 | 0.22 | 11.5 | 11.5 |
| 0.05 | 0.26 | 11.3 | 13.4 |
| 0.10 | 0.30 | 8.6 | 12.7 |
| 0.20 | 0.37 | 3.0 | 11.3 |
| 0.30 | 0.45 | 0.0 | 9.9 |
| 0.50 | 0.61 | 0.0 | 7.1 |
| 0.80 | 0.84 | 0.0 | 2.8 |

**data sets with address, licence and checksum or commit** (`data_sources.csv`)

| Set | Used for | Address | Licence | SHA-256 or commit |
|---|---|---|---|---|
| TempReason, L2 | real histories, list | huggingface.co/datasets/tonytan48/TempReason | CC BY-SA 3.0 | 9292d14519e3 |
| endoflife.date | software | github.com/endoflife-date/endoflife.date | MIT | 67593e3350ea |
| LongMemEval-S, cleaned | development, kinds, published rules | huggingface.co/datasets/xiaowu0162/longmemeval-cleaned | MIT | d6f21ea9d60a |
| BEAM, 100K | development, kinds | huggingface.co/datasets/Mohammadta/BEAM | CC BY-SA 4.0 | c0519be25907 |
| ValidMem | test | huggingface.co/datasets/Zhou11Alex/ValidMem | CC BY 4.0 | abb03ef86735 |
| Memora | test | github.com/geniesinc/Memora | Apache-2.0 | 192502af5d8f |
| MemBench, knowledge update | kinds | github.com/import-myself/Membench | MIT | ab4851ff4689 |
| RUMBA, English | kinds, similarity | huggingface.co/datasets/ai-forever/RUMBA | MIT | 909651a69ba4 |
| LoCoMo | similarity | github.com/snap-research/locomo | CC BY-NC 4.0 | 79fa87e90f04 |
| StaleBench, release | published answers | github.com/thenexuslab/stalebench-release | CC0 (data) | commit 724fccc1ec4c |
| Fortunate Recall, archive | published lists, stores | zenodo.org/records/20067778 | CC BY 4.0 | record 20067778 |
| Answers of Izgorodin et al. | published answers | github.com/mnemoverse/merge-accountability | Apache-2.0 | commit 7f575c1799 |
| Verdicts of MemFSM | published answers | github.com/zhoushuo119-creator/MemFSM | CC BY 4.0 | commit 4bf1957218 |
| Answers of post-graph-rag | check of the value match | github.com/crajah/post-graph-rag | Apache-2.0 | commit 27cc51ebff |

**language models with their fixed revisions** (`models.csv`)

| Model | Revision | Used for | Licence |
|---|---|---|---|
| Qwen/Qwen3-1.7B-GGUF, 8 bits | 90862c4b9d27 | test, router, answers | Apache-2.0 |
| Qwen/Qwen3-4B-GGUF, 8 bits | bc640142c66e | larger model of the check | Apache-2.0 |
| sentence-transformers/all-MiniLM-L6-v2, 8 bits | 1110a243fdf4 | similarity of notes | Apache-2.0 |

**the losses behind the predictions, in points, with the number of questions** (`losses_used.csv`)

| Losses | b | c1 | c | c0 |
|---|---|---|---|---|
| Development sets, for ValidMem and Memora | 12.0 (182) | 60.6 (182) | 33.3 (45) | 72.6 (182) |
| The same, earlier state, for the real histories | 12.9 | not needed | 28.2 | not needed |
| The larger model on development dialogues, for the real histories | 15.3 | not needed | 34.8 | not needed |
| Own, real histories | 6.7 (15) | not needed | 30.0 (10) | not needed |
| Own, ValidMem | 33.3 (6) | 66.7 (6) | 80.0 (5) | 50.0 (2) |
| Own, Memora | 16.7 (6) | 83.3 (6) | 20.0 (5) | 75.0 (4) |
| StaleBench, Qwen2.5-14B, no dates | 40.3 (318) | 58.5 (318) | none | none |

**what each design hid or showed in the lists that were read, percent** (`rates_used.csv`)

| Set | Design | p1 | p2 | p3 | p4 |
|---|---|---|---|---|---|
| Real histories | The four designs without a list | 98 | 0 | 100 | – |
|  | The two designs with a list | 76 | 0 | 80 | – |
| Real histories, larger model | The four designs without a list | 100 | 0 | 100 | – |
|  | The two designs with a list | 80 | 0 | 77 | – |
| ValidMem | Close at once | 76 | 24 | 100 | 57 |
|  | Mark and route | 71 | 18 | 94 | 43 |
|  | Test when asked | 71 | 29 | 100 | 57 |
|  | Test and route | 65 | 24 | 94 | 43 |
| Memora | Close at once | 71 | 6 | 94 | 70 |
|  | Mark and route | 29 | 0 | 47 | 10 |
|  | Test when asked | 6 | 94 | 100 | 100 |
|  | Test and route | 6 | 35 | 47 | 20 |

**memories of StaleBench judged by the record that wrote a note last, not by its text** (`systems_records.csv`)

| Memory | Full names: p1 | Full names: p2 | Full names: Pred. | Full names: Measured | Short names: p1 | Short names: p2 | Short names: Pred. | Short names: Measured |
|---|---|---|---|---|---|---|---|---|
| Overwrite above similarity | 84 | 3 | 32.3 | 34.9 | 63 | 6 | 21.7 | 33.1 |
| Overwrite by exact name | 99 | 1 | 38.9 | 41.1 | 13 | 1 | 4.8 | 4.3 |
| Overwrite by similar name | 100 | 0 | 40.2 | 42.5 | 91 | 6 | 33.4 | 46.0 |
| The same, other search | 100 | 0 | 40.2 | 42.5 | 91 | 6 | 33.4 | 45.3 |
| Mem0 0.1.118, Q | 86 | 1 | 33.9 | 14.4 | 63 | 4 | 23.1 | 6.5 |
| Mem0 0.1.118, 2nd prompt, Q | 90 | 0 | 36.1 | 10.3 | 58 | 1 | 23.0 | 6.5 |
| Mem0 0.1.118, 2nd prompt, G | 80 | 19 | 21.0 | 23.3 | 66 | 25 | 11.9 | 22.3 |
| Mem0 2.0.11, Q | 10 | 18 | -6.6 | 5.5 | 2 | 21 | -11.3 | 15.1 |
| Graphiti, Q | 3 | 3 | -0.5 | 2.1 | 3 | 14 | -6.8 | -0.7 |
| Graphiti, valid first, Q | 86 | 5 | 31.7 | 32.9 | 72 | 15 | 20.1 | 33.1 |
| LangMem, Q | 77 | 10 | 25.1 | 26.0 | 51 | 40 | -2.6 | 18.0 |
| LangMem, G | 83 | 15 | 24.5 | 3.4 | 76 | 20 | 18.6 | -2.9 |
| ERASE, rebuilt, Q | 85 | 13 | 26.6 | 28.8 | 78 | 12 | 24.5 | 36.0 |
| ERASE, rebuilt, G | 93 | 1 | 36.7 | 40.4 | 74 | 3 | 28.1 | 38.8 |

**our small check: predicted and measured change against a list with all notes, in points** (`check_table.csv`)

| Set and designs | Predicted, losses: dev. sets | Predicted, losses: own | Measured |
|---|---|---|---|
| **Real histories**, 75 questions, all notes shown, 66 percent right on present and 32 on past ones | – | – | – |
| Four designs without a list | 3.8 | -1.4 | 19.6 [8.7, 30.6] |
| Two designs with a list | 2.8 | -1.3 | 19.6 [8.7, 30.6] |
| Date rule, told, and by labels | 9.9 | 5.1 | 26.6 [16.0, 36.8] |
| **Same, larger model**, 60 questions, all notes shown, 87 percent right on present and 43 on past ones | – | – | – |
| Four designs without a list | 4.4 | – | -4.2 [-11.2, 4.7] |
| Two designs with a list | 3.8 | – | -2.1 [-9.0, 6.9] |
| Date rule, told, and by labels | 12.0 | – | 5.2 [0.0, 13.8] |
| **ValidMem**, 27 questions, all notes shown, 82 percent right on present and 36 on past ones | – | – | – |
| Close at once, test when asked | -23.3 | -19.5 | -35.8 [-66.1, -5.4] |
| Mark and route, test and route | -19.8 | -17.1 | -28.7 [-57.3, -1.3] |
| Mark, date rule | -18.7 | -8.4 | -31.8 [-61.6, -0.2] |
| Told, test at either moment | -16.0 | -2.1 | -27.9 [-57.7, 1.4] |
| By labels | 9.4 | 26.1 | 7.1 [0.0, 22.3] |
| **Memora**, 29 questions, all notes shown, 91 percent right on present and 33 on past ones | – | – | – |
| Close at once | -16.5 | -12.7 | -16.0 [-38.7, 10.2] |
| Mark and route | 1.2 | 4.1 | -1.8 [-24.6, 21.3] |
| Mark and route, date rule or told | -9.3 | -8.3 | -8.7 [-31.1, 15.8] |
| Test when asked | -68.5 | -82.0 | -79.7 [-100.8, -54.7] |
| Test and route | -26.9 | -33.5 | -32.8 [-59.3, -9.2] |
| Test when asked, told | -61.2 | -77.6 | -74.3 [-96.8, -48.6] |
| By labels | 9.4 | 13.0 | 0.0 [-22.3, 22.3] |

**our small check: one design minus another, in points with 95 percent intervals** (`contrast_table.csv`)

| Compared | Router | Real histories | Same, larger model | ValidMem | Memora |
|---|---|---|---|---|---|
| Marks set on arrival against closing at once | language model | 0.0 | 0.0 | 7.1 [0.0, 23.5] | 14.1 [4.7, 23.4] |
|  | language model, with the day | -1.6 [-5.0, 0.0] | 0.0 | 7.1 [0.0, 23.5] | 8.7 [0.0, 19.6] |
|  | date rule | 7.0 [3.0, 10.9] | 9.4 [5.6, 13.5] | 4.0 [0.0, 9.7] | 7.3 [1.8, 13.9] |
|  | word rule | 7.0 [3.0, 10.9] | 9.4 [5.6, 13.5] | 7.9 [2.0, 14.5] | 7.3 [1.8, 13.9] |
|  | told | 7.0 [3.0, 10.9] | 9.4 [5.6, 13.5] | 7.9 [2.0, 14.5] | 7.3 [1.8, 13.9] |
| Test at the question against closing at once | no router | 0.0 | 0.0 | 0.0 | -63.8 [-82.3, -41.3] |
|  | language model | 0.0 | 0.0 | 7.1 [0.0, 23.5] | -16.8 [-39.3, 8.3] |
|  | told | 7.0 [3.0, 10.9] | 9.4 [5.6, 13.5] | 7.9 [2.0, 14.5] | -58.3 [-81.1, -31.8] |
| Test at the question against marks | language model | 0.0 | 0.0 | 0.0 | -31.0 [-48.7, -13.5] |
|  | told | 0.0 | 0.0 | 0.0 | -65.6 [-85.7, -42.2] |

**the kinds of fact, and whether two facts of one kind can hold at once** (`fact_kinds.csv`)

| Kind | Definition | Two at once |
|---|---|---|
| home or place | where a person lives or stays, or where a thing is kept | no |
| fixed personal data | name, birthday, age, height, origin, phone number, address of a person | no |
| price or budget | a price, cost, budget, income or other sum of money | no |
| plan, date or goal | when, where or how something planned will take place; a decision, deadline, goal or limit | no |
| routine | how often, at what time or how long something is done regularly | no |
| running total or progress | how much, how many or how long so far, or whether something is done; it only grows | no |
| count or level at present | how many there are or how high something is right now; it can go up and down | no |
| setting or property | how a device, program, recipe, room or rule is set up; version, size, colour | no |
| work or study | employer, position, school, course or membership of a person | yes |
| person or relation | who is somebody's partner, friend, doctor, teacher or teammate; marital status | yes |
| preference or thing used | what a person likes, chooses, owns or uses: hobby, brand, diet, app, car, current project | yes |
| result or event | one of a series, true for its own date: a score, record, measurement, purchase or trip | yes |

**changed facts in four sets of conversations, by kind** (`personal_table.csv`)

| Kind of fact | Two at once | Pairs | Holds | Needed |
|---|---|---|---|---|
| result or event | yes | 36 | 18 | 3 |
| preference or thing used | yes | 88 | 5 | 0 |
| work or study | yes | 83 | 2 | 0 |
| setting or property | no | 34 | 2 | 1 |
| plan, date or goal | no | 236 | 1 | 2 |
| fixed personal data | no | 90 | 0 | 0 |
| running total or progress | no | 66 | 0 | 1 |
| count or level at present | no | 52 | 0 | 4 |
| price or budget | no | 40 | 0 | 0 |
| routine | no | 28 | 0 | 3 |
| home or place | no | 12 | 0 | 1 |
| person or relation | yes | 6 | 0 | 0 |
| All kinds | – | 771 | 28 | 15 |

**ten relations of Wikidata: does the older fact still hold when the next one begins, and do questions need it, percent** (`closing_wikidata.csv`)

| Relation | Changes | Still holds | Ends then | Had ended | Questions | Need, this fact | Need, any value | At most | TempReason |
|---|---|---|---|---|---|---|---|---|---|
| position held | 3,814 | 29.6 [27.8, 31.5] | 34.8 | 35.5 | 8,355 | 24.7 [23.3, 26.2] | 12.2 [11.0, 13.4] | 39.1 | 12.2 |
| sports team | 9,225 | 11.1 [10.4, 11.8] | 47.0 | 41.9 | 15,659 | 10.3 [9.6, 11.0] | 4.5 [4.1, 5.0] | 14.0 | 9.3 |
| employer | 3,372 | 9.9 [8.7, 11.1] | 26.1 | 64.0 | 6,209 | 8.4 [7.2, 9.7] | 3.5 [2.7, 4.2] | 22.1 | 4.9 |
| school | 2,991 | 5.7 [4.9, 6.6] | 14.8 | 79.5 | 7,408 | 3.6 [2.9, 4.2] | 1.6 [1.2, 2.1] | 8.2 | 1.2 |
| owner | 2,722 | 3.1 [2.3, 4.1] | 79.9 | 16.9 | 4,890 | 3.3 [2.4, 4.4] | 1.3 [0.8, 1.8] | 11.5 | 1.0 |
| party | 2,857 | 2.4 [1.8, 3.0] | 61.1 | 36.5 | 5,317 | 1.9 [1.3, 2.5] | 0.8 [0.5, 1.2] | 11.1 | 2.4 |
| head coach | 9,436 | 2.2 [1.8, 2.7] | 47.0 | 50.8 | 11,313 | 1.8 [1.4, 2.2] | 0.4 [0.3, 0.6] | 4.3 | 1.7 |
| head of state | 1,318 | 2.0 [1.1, 3.0] | 80.3 | 17.7 | 1,406 | 0.8 [0.1, 1.9] | 0.2 [0.0, 0.5] | 3.4 | 0.7 |
| chair | 8,041 | 1.3 [0.9, 1.7] | 71.6 | 27.1 | 12,917 | 0.8 [0.6, 1.1] | 0.2 [0.1, 0.4] | 4.0 | 1.5 |
| head of government | 5,394 | 1.2 [0.3, 2.9] | 73.4 | 25.4 | 8,414 | 1.0 [0.4, 1.9] | 0.4 [0.2, 0.6] | 3.0 | 1.2 |

**the same by the pair of values that follow each other** (`two_values.csv`)

| Relation | Compared by | Old value, then new value | Changes | Still holds |
|---|---|---|---|---|
| position held | wording | seat, then next seat of the same house | 471 | 2.1 [0.9, 3.5] |
|  | wording | post, then a similar post | 211 | 15.6 [10.3, 21.2] |
|  | wording | seat, then seat in another house | 497 | 28.0 [23.0, 33.0] |
|  | wording | post, then another post | 3,078 | 34.0 [31.8, 36.1] |
|  | wording | seat, then a post | 855 | 35.2 [31.3, 39.3] |
|  | wording | post, then a seat | 654 | 43.0 [38.4, 47.3] |
| sports team | wording | club, then club | 11,268 | 5.3 [4.8, 5.7] |
|  | wording | national team, then national team | 358 | 12.0 [8.7, 15.7] |
|  | wording | national team, then club | 1,035 | 29.0 [26.2, 31.9] |
|  | wording | club, then national team | 928 | 66.3 [63.1, 69.4] |
|  | class | both values share a class | 6,574 | 4.8 [4.3, 5.4] |
|  | class | the values share no class | 2,650 | 26.5 [24.7, 28.3] |
| employer | class | both values share a class | 1,034 | 7.7 [6.0, 9.5] |
|  | class | the values share no class | 2,332 | 10.8 [9.3, 12.3] |
| school | class | both values share a class | 1,212 | 4.4 [3.3, 5.5] |
|  | class | the values share no class | 1,766 | 6.6 [5.5, 7.8] |
| owner | class | the values share no class | 949 | 2.3 [1.4, 3.4] |
|  | class | both values share a class | 1,738 | 3.6 [2.5, 5.0] |
| party | class | both values share a class | 2,202 | 2.2 [1.6, 2.8] |
|  | class | the values share no class | 611 | 3.1 [1.8, 4.6] |

**three memories and the dated questions on Wikidata, percent of the questions** (`closing_questions.csv`)

| Memory | A right fact in view | An outdated fact in view | Fact asked for hidden |
|---|---|---|---|
| close nothing | 100.0 [100.0, 100.0] | 66.5 [66.0, 67.0] | 0.0 [0.0, 0.0] |
| close the seven listed relations | 99.8 [99.7, 99.8] | 28.7 [28.0, 29.4] | 0.6 [0.5, 0.7] |
| close every relation | 98.6 [98.5, 98.7] | 11.3 [10.9, 11.8] | 3.3 [3.1, 3.5] |

**memories of StaleBench that use short names: predicted and measured change, in points** (`systems_short.csv`)

| Memory | p1 | p2 | Pred. | Measured |
|---|---|---|---|---|
| Overwrite above similarity | 63 | 4 | 23.4 | 33.1 [24.1, 42.3] |
| Overwrite by exact name | 13 | 1 | 4.8 | 4.3 [1.4, 7.9] |
| Overwrite by similar name | 91 | 6 | 33.4 | 46.0 [36.8, 55.1] |
| The same, other search | 91 | 6 | 33.4 | 45.3 [36.0, 54.3] |
| Mem0 0.1.118, Q | 14 | 7 | 1.3 | 6.5 [-0.7, 13.9] |
| Mem0 0.1.118, 2nd prompt, Q | 12 | 4 | 2.8 | 6.5 [0.7, 12.6] |
| Mem0 0.1.118, 2nd prompt, G | 65 | 22 | 13.7 | 22.3 [11.4, 33.1] |
| Mem0 2.0.11, Q | 1 | 14 | -7.7 | 15.1 [5.0, 25.7] |
| Graphiti, Q | 3 | 14 | -6.8 | -0.7 [-9.0, 7.5] |
| Graphiti, valid first, Q | 70 | 14 | 20.0 | 33.1 [22.7, 43.6] |
| LangMem, Q | 51 | 27 | 5.0 | 18.0 [5.9, 29.9] |
| LangMem, G | 19 | 14 | -0.6 | -2.9 [-14.5, 9.4] |
| ERASE, rebuilt, Q | 74 | 9 | 24.8 | 36.0 [26.1, 45.7] |
| ERASE, rebuilt, G | 73 | 3 | 27.6 | 38.8 [29.9, 47.8] |

**the same memories with full names** (`systems_full.csv`)

| Memory | p1 | p2 | Pred. | Measured |
|---|---|---|---|---|
| Overwrite above similarity | 86 | 1 | 34.3 | 34.9 [26.0, 43.9] |
| Overwrite by exact name | 99 | 1 | 38.9 | 41.1 [32.7, 49.7] |
| Overwrite by similar name | 100 | 0 | 40.3 | 42.5 [34.5, 50.7] |
| The same, other search | 100 | 0 | 40.3 | 42.5 [34.5, 50.7] |
| Mem0 0.1.118, Q | 32 | 8 | 8.2 | 14.4 [6.1, 22.8] |
| Mem0 0.1.118, 2nd prompt, Q | 28 | 5 | 8.1 | 10.3 [3.4, 17.8] |
| Mem0 0.1.118, 2nd prompt, G | 79 | 18 | 21.2 | 23.3 [13.6, 32.9] |
| Mem0 2.0.11, Q | 1 | 4 | -1.9 | 5.5 [-2.1, 13.1] |
| Graphiti, Q | 3 | 2 | -0.1 | 2.1 [-5.6, 9.7] |
| Graphiti, valid first, Q | 85 | 3 | 32.2 | 32.9 [24.0, 41.8] |
| LangMem, Q | 74 | 9 | 24.6 | 26.0 [16.3, 35.9] |
| LangMem, G | 15 | 9 | 0.9 | 3.4 [-8.8, 15.8] |
| ERASE, rebuilt, Q | 81 | 10 | 26.9 | 28.8 [19.0, 38.1] |
| ERASE, rebuilt, G | 93 | 1 | 36.7 | 40.4 [32.0, 49.0] |

**changed facts by kind and set, first pass of the labels** (`personal_kinds.csv`)

| Kind | LongMemEval | BEAM | RUMBA | MemBench | Can still hold, first pass | Can still hold, second pass | Asks for the past | Needs both |
|---|---|---|---|---|---|---|---|---|
| home or place | 4 | 0 | 8 | 0 | 0 | 0 | 1 | 0 |
| fixed personal data | 0 | 0 | 8 | 82 | 0 | 0 | 0 | 0 |
| price or budget | 1 | 38 | 1 | 0 | 0 | 1 | 0 | 0 |
| plan, date or goal | 3 | 40 | 50 | 143 | 1 | 1 | 1 | 1 |
| routine | 9 | 15 | 4 | 0 | 0 | 0 | 1 | 2 |
| running total or progress | 28 | 30 | 8 | 0 | 0 | 1 | 1 | 0 |
| count or level at present | 11 | 38 | 3 | 0 | 0 | 0 | 2 | 2 |
| setting or property | 2 | 17 | 15 | 0 | 2 | 2 | 0 | 1 |
| work or study | 0 | 0 | 24 | 59 | 2 | 2 | 0 | 0 |
| person or relation | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| preference or thing used | 4 | 0 | 68 | 16 | 5 | 3 | 0 | 0 |
| result or event | 8 | 22 | 6 | 0 | 18 | 23 | 3 | 0 |

**published rules on LongMemEval: share of the questions for which they hide or show the wrong note** (`published_rules.csv`)

| Works on | Rule | Old note is | p1 | p2 | p3 | p4 |
|---|---|---|---|---|---|---|
| messages | similarity search | shown | 2 [0, 6] | 2 [0, 6] | 4 [0, 9] | 4 [1, 9] |
|  | BM25 | shown | 2 [0, 6] | 2 [0, 6] | 6 [0, 12] | 4 [1, 9] |
|  | LangChain, time-weighted | ranked lower | 26 [15, 38] | 28 [16, 40] | 60 [47, 73] | 60 [50, 70] |
|  | Generative Agents | ranked lower | 54 [40, 67] | 24 [13, 36] | 86 [75, 94] | 58 [48, 68] |
|  | MemoryBank | forgotten by age | 9 [2, 18] | 91 [82, 98] | 100 [100, 100] | 76 [67, 84] |
|  | newest first | ranked lower | 83 [73, 93] | 4 [0, 9] | 86 [76, 94] | 48 [38, 58] |
| extracted facts | Mem0, 2026 | shown | 0 [0, 0] | 0 [0, 0] | 2 [0, 7] | 0 [0, 0] |
|  | Mem0, 2025 | overwritten | 9 [0, 19] | 0 [0, 0] | 14 [5, 25] | 0 [0, 0] |
|  | Graphiti | shown with its end | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 2 [0, 6] |
|  | Graphiti, date filter | hidden | 9 [0, 19] | 3 [0, 10] | 16 [7, 28] | 2 [0, 6] |
|  | MemStrata | closed | 17 [6, 31] | 9 [0, 19] | 26 [15, 39] | 7 [2, 14] |
|  | post-graph-rag | closed if on the list | 0 [0, 0] | 0 [0, 0] | 2 [0, 7] | 0 [0, 0] |
|  | Fortunate Recall | closed by category | 20 [7, 34] | 20 [8, 34] | 45 [31, 59] | 23 [13, 34] |
|  | Fortunate Recall, as stored | closed by category | 9 [0, 19] | 3 [0, 9] | 14 [5, 25] | 2 [0, 6] |

**turns without any change that a rule on similarity would close, percent** (`alarms_all.csv`)

| Set | Sessions | Turns | Histories | Similarity from which a turn closes the older one: 0.50 | Similarity from which a turn closes the older one: 0.55 | Similarity from which a turn closes the older one: 0.60 | Similarity from which a turn closes the older one: 0.65 | Similarity from which a turn closes the older one: 0.70 | Similarity from which a turn closes the older one: 0.75 | Similarity from which a turn closes the older one: 0.80 | Similarity from which a turn closes the older one: 0.85 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LongMemEval | as it comes | 121,565 | 500 | 7.8 | 4.4 | 2.4 | 1.3 | 0.7 | 0.4 | 0.2 | 0.2 |
| RUMBA | as it comes | 15,875 | 85 | 17.4 | 11.3 | 7.3 | 4.5 | 2.9 | 1.8 | 1.2 | 0.8 |
| RUMBA | mixed | 67,509 | 340 | 5.0 | 2.5 | 1.2 | 0.7 | 0.3 | 0.2 | 0.1 | 0.1 |
| LoCoMo | as it comes | 4,452 | 10 | 63.7 | 53.5 | 40.6 | 26.2 | 13.1 | 5.8 | 2.2 | 0.9 |
| LoCoMo | mixed | 17,541 | 40 | 49.5 | 32.6 | 17.9 | 8.3 | 3.1 | 0.9 | 0.3 | 0.1 |
