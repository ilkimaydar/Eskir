"""The run MEM-52 (does Qwen3-8B follow the dates of the notes or take the last line?); no model runs here.
Plan, fixed before the run: plans/PLAN_MEM52.md. Pools the answers of the parts that came back with the program that was hashed with the plan (src/reading_order/order_eval.py)
and writes order.json (all values), order_table.csv and order_rows.csv (one row per question and form). Usage: python3 -B order.py FOLDER"""
import csv
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
JOB = os.path.join(ROOT, "src", "reading_order")


def main(save):
    sys.path[:0] = [JOB, os.path.join(ROOT, "src", "reading")]
    import order_eval as E
    import order_lists as O
    parts = sorted(glob.glob(os.path.join(ROOT, "results", "reading", "MEM-52*", "answers.json")))
    items, ans, stat = json.load(open(f"{JOB}/questions.json", encoding="utf-8")), {}, {}
    for p in parts:
        a = json.load(open(p, encoding="utf-8"))
        assert not set(a) & set(ans), "a question stands in two parts"
        ans.update(a)
        r = json.load(open(p.replace("answers.json", "result.json"), encoding="utf-8"))
        stat[p.split("/")[-2]] = {k: r[k] for k in ("questions", "decision", "against the answers of MEM-51 at 16 bits, sorted", "part", "groups read", "peak memory GB")} | {"lm": {k: r["lm"][k] for k in ("file", "settings", "minutes", "calls", "cut", "answers at the token limit")}}
    res, rows = E.evaluate(items, ans)
    same = [v["against the answers of MEM-51 at 16 bits, sorted"] for v in stat.values()]
    res["against 16 bits"] = {k: sum(x[k] for x in same) for k in same[0]}
    out = {"answers": {os.path.relpath(p, os.path.join(ROOT, "results", "reading")): hashlib.sha256(open(p, "rb").read()).hexdigest() for p in parts}, "result": res, "parts": stat}
    os.makedirs(save, exist_ok=True)
    json.dump(out, open(f"{save}/order.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    T = []
    for form, name in (("sorted", "Sorted, with dates"), ("random", "Random order, with dates"), ("no dates", "Sorted, without dates")):
        r = {"form": name}
        for k, tag in (("present", "now"), ("past", "past")):
            v = res[k]
            loss = v.get(f"loss, {form}")
            r |= {f"{tag}.right": v[f"right, {form}"]["value"], f"{tag}.loss": loss["value"] if loss else "", f"{tag}.lo": loss["lo"] if loss else "", f"{tag}.hi": loss["hi"] if loss else "", f"{tag}.last": v[f"last line valid, {form}"]["value"]}
        T.append(r)
    for name, R in (("order_table", T), ("order_rows", [{"question": r["id"], "subject": r["subject"], "kind": r["kind"], "facts": r["facts"], "form": f, "points": 100 * int(r[f]["right"]), **{k: int(v) for k, v in r[f].items()}} for r in rows for f in O.FORMS if f in r])):
        with open(f"{save}/{name}.csv", "w", encoding="utf-8", newline="") as h:
            w = csv.DictWriter(h, list(R[0]))
            w.writeheader()
            w.writerows(R)
    return out


if __name__ == "__main__":
    o = main(sys.argv[1])
    print(json.dumps(o["result"], indent=1)[:6000])
    print({k: v for k, v in o["parts"].items()})
