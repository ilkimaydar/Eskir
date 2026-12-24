"""numbers_main.py with names for the larger models of amendment 2 (Qwen3-8B q8b, Phi-4 phi4). Nothing else differs; the program of the design step is imported and not copied.
Usage: as numbers_main.py: python3 -B numbers_more.py EVAL.json OUT.json real|standin FOLDER [FOLDER ...]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numbers_main as N                                                   # noqa: E402

N.mod = lambda m: {"qwen3-1.7b": "q17", "qwen3-4b": "q4b", "qwen3-8b": "q8b", "phi-4": "phi4"}[m]
if __name__ == "__main__":
    N.main()
