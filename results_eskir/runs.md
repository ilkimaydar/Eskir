# Our runs
`python3 run_eskir_benchmarks.py --run NAME` starts one of them inside [`study/`](../study); `--dry` only prints its command. The minutes are those of our machine: Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13.

| name | what | minutes | command |
|---|---|---|---|
| MEM-33 | TempReason, tkbc archive, seats of the US Congress, software versions: does the old fact still hold | 1.3 | `` cd src/facts; PYTHONPATH=../reading python3 run.py OUT `` |
| MEM-35 | Wikidata: how often the old fact is still true when the new one begins (nine relations) | 73.7 | `` cd src/facts; python3 wd.py OUT `` |
| MEM-41 | the same from the service of Wikidata itself (head of state) | 100.9 | `` cd src/facts; python3 official.py OUT `` |
| MEM-38b | 81,888 dated questions about Wikidata, with every rule of closing | 62.5 | `` cd src/facts; PYTHONPATH=../reading python3 unfiltered.py OUT `` |
| MEM-31 | ordinary turns that a similarity rule closes, three sets of dialogues | 13.0 | `` cd src/facts; PYTHONPATH=../reading python3 alarms.py OUT --jobs 6 `` |
| MEM-17f | lists of five memories of the seven rules of StaleBench | 0.8 | `` cd src/published; python3 run_stale_lists.py lists.json `` |
| MEM-18 | published rules on the histories of LongMemEval | 294.6 | `` cd src/published_rules; python3 run_rules.py `` |
| MEM-01 | what an outdated and what a missing note cost Qwen3-1.7B, with a first part for Qwen3-4B (three runs when we measured; the program makes them in one) | 212.5 | `` cd src/losses; python3 measure_losses.py qwen3-1.7b OUT `` |
| MEM-53 | the candidate lists of all 745 drawn questions of ValidMem and Memora, also of those that the runs left out: which needed notes come into view once outdated ones are hidden (no reading model) | 5.3 | `` cd src/reading; python3 list_room.py `` |
| MEM-S1 | real histories: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | 27.0 | `` cd src/reading; python3 run_facts.py qwen3-1.7b 8 26 1/4 `` |
| MEM-S4 | real histories: tests, routes and answers of Qwen3-4B (GGUF file with 8 bits, llama.cpp on 8 threads) | 46.1 | `` cd src/reading; python3 run_facts.py qwen3-4b 8 53 1/4 24,16,0 120,120 `` |
| MEM-S2 | ValidMem: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | 17.9 | `` cd src/reading; python3 run_dialogues.py validmem qwen3-1.7b 8 26 1/6 193,150,42 --plan $(cat PLAN_SEALED.md PLAN_SEALED_AMENDMENT_1.md \| sha256sum \| cut -c1-64) `` |
| MEM-S3a | Memora: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | 19.2 | `` cd src/reading; python3 run_dialogues.py memora qwen3-1.7b 8 26 1/12 150,150,60 --plan $(cat PLAN_SEALED.md PLAN_SEALED_AMENDMENT_1.md \| sha256sum \| cut -c1-64) `` |
| MEM-S3b | Memora: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | 18.9 | `` cd src/reading; python3 run_dialogues.py memora qwen3-1.7b 8 26 2/12 150,150,60 --plan $(cat PLAN_SEALED.md PLAN_SEALED_AMENDMENT_1.md \| sha256sum \| cut -c1-64) `` |
| MEM-25a | exchanged dates: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | 71.0 | `` cd src/reading; python3 run_twins.py qwen3-1.7b 8 70 1/1 `` |
| MEM-R1 | the router once more, with the day of asking in its prompt: tests, routes and answers of Qwen3-1.7B (GGUF file with 8 bits, llama.cpp on 8 threads) | 5.7 | `` cd src/reading; python3 router_date.py 18.5 `` |
| MEM-51 | two larger models, Qwen3-8B and phi-4 (16 bits, transformers, on a graphics processor NVIDIA A100 with 80 GB): losses, then tests, routes and answers for the real histories, ValidMem and Memora | 33.0 | `` bash src/reading_large/run.sh out/large_run `` |
| MEM-52a | do the dates count or the place in the list: the same dated notes in order of time, shuffled, and without dates, read by Qwen3-8B (GGUF file with 4 bits, llama.cpp on 8 threads), part 1 of 2 | 46.6 | `` cd src/reading_order; PYTHONPATH=../reading python3 order_read.py 1/2 47 `` |
| MEM-52b | do the dates count or the place in the list: the same dated notes in order of time, shuffled, and without dates, read by Qwen3-8B (GGUF file with 4 bits, llama.cpp on 8 threads), part 2 of 2 | 46.8 | `` cd src/reading_order; PYTHONPATH=../reading python3 order_read.py 2/2 47 `` |
