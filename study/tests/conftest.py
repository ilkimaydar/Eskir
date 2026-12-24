"""Lets the tests find the programs of this package. Run all tests with: python3 -m pytest -q tests"""
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
for d in ("reading", "facts", "published", "evaluation", "tables"):
    p = os.path.join(SRC, d)
    if p not in sys.path:
        sys.path.append(p)
