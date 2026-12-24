"""published_account.py once more, with eight more digits for every value: a value that is rounded twice (to two digits in published_account.json, to one in the
text) can end in a wrong digit. Same arguments as published_account.py; writes published_account_exact.json into the out folder."""
import builtins
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    plain, out = builtins.round, sys.argv[4]
    sys.path[:0] = [HERE]
    sys.argv = [os.path.join(HERE, "published_account.py"), *sys.argv[1:4], os.path.join(out, "exact"), *sys.argv[5:]]
    builtins.round = lambda x, digits=None: plain(x) if digits is None else plain(x, digits + 8)
    runpy.run_path(sys.argv[0], run_name="__main__")
    builtins.round = plain
    os.replace(os.path.join(out, "exact", "published_account.json"), os.path.join(out, "published_account_exact.json"))
    print("written:", os.path.join(out, "published_account_exact.json"))
