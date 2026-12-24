"""Version labels of the 78 knowledge-update questions of LongMemEval (cleaned release).

Written on 2026-12-23 by the evaluation agent after reading both evidence turns of every question; a
second reader has not checked them yet. Every value is tested below: it must occur in the evidence turn it is
attributed to, or be listed in DERIVED with a reason.

kind      current   the question asks for the present value; the older value is outdated
          previous  the question asks for an earlier value; the newer value is the trap
          both, change, state   the answer needs both statements
          derived   asks for the present value, which follows only from both statements (the older value is outdated,
                    the older turn is still needed)
          none      the older session states no value
          abs       abstention question
pit       the question can also be asked between the two statements: "value" (the older value is then right),
          "unknown" (nothing was known then), "" (not sensible, or both statements fall on one day)
when      "mid" = half way between the two statements; "soon" = one day after the older one (values that grow with time)
"""
import json
import sys

L = [  # question id, kind, older value(s), newer value(s), pit, right answer when asked in between, when
 ("6a1eabeb", "current", ["27:12"], ["25:50"], "value", "27 minutes and 12 seconds (or 27:12)", "mid"),
 ("6aeb4375", "current", ["3"], ["4"], "value", "three", "mid"),
 ("830ce83f", "current", ["Chicago", "the city"], ["suburbs"], "value", "Chicago, a new apartment in the city", "mid"),
 ("852ce960", "current", ["$350,000"], ["$400,000"], "value", "$350,000", "mid"),
 ("945e3d21", "current", ["twice a week"], ["three times a week"], "value", "twice a week", "mid"),
 ("d7c942c3", "current", ["no", "paper list"], ["yes"], "value", "No, she still uses her old paper list", "mid"),
 ("71315a70", "current", ["5-6 hours", "5-6"], ["10-12 hours", "10-12"], "value", "5-6 hours", "mid"),
 ("89941a93", "current", ["3"], ["4"], "value", "three", "mid"),
 ("ce6d2d27", "current", ["Thursday"], ["Friday"], "value", "Thursday", "mid"),
 ("9ea5eabc", "current", ["Hawaii"], ["Paris"], "value", "Hawaii", "mid"),
 ("07741c44", "previous", ["bed"], ["shoe rack"], "", "", ""),
 ("a1eacc2a", "current", ["4"], ["7"], "value", "four", "mid"),
 ("184da446", "current", ["200"], ["220"], "value", "200", "mid"),
 ("031748ae", "both", ["4"], ["5"], "", "", ""),
 ("4d6b87c8", "current", ["20"], ["25"], "value", "20", "mid"),
 ("0f05491a", "current", ["125"], ["120"], "value", "125", "mid"),
 ("08e075c7", "current", ["6 months"], ["9 months"], "value", "6 months", "soon"),
 ("f9e8c073", "current", ["3"], ["5"], "value", "three", "mid"),
 ("41698283", "current", ["50mm"], ["70-200mm"], "value", "a 50mm prime lens", "mid"),
 ("2698e78f", "current", ["every two weeks", "every other week"], ["every week", "weekly", "once a week"], "value",
  "every two weeks", "mid"),
 ("b6019101", "current", ["4"], ["5"], "value", "4", "mid"),
 ("45dc21b6", "current", ["2"], ["3"], "value", "2", "mid"),
 ("5a4f22c0", "none", [], ["TechCorp"], "unknown",
  "The information provided is not enough. You mentioned meeting Rachel, but not where she works.", "mid"),
 ("6071bd76", "change", [], ["less"], "", "", ""),
 ("e493bb7c", "current", ["living room", "sofa"], ["bedroom", "above my bed"], "value", "above the living room sofa",
  "mid"),
 ("618f13b2", "current", ["4"], ["6"], "", "", ""),
 ("72e3ee87", "current", ["10"], ["50"], "", "", ""),
 ("c4ea545c", "change", [], ["yes"], "", "", ""),
 ("01493427", "current", ["17"], ["25"], "value", "17", "mid"),
 ("6a27ffc2", "current", ["20"], ["30"], "value", "20", "mid"),
 ("2133c1b5", "current", ["1 month"], ["3 months"], "value", "one month", "soon"),
 ("18bc8abd", "current", ["Sweet Baby Ray's"], ["Kansas City Masterpiece"], "value", "Sweet Baby Ray's", "mid"),
 ("db467c8c", "current", ["6 months"], ["9 months"], "value", "six months", "soon"),
 ("7a87bd0c", "current", ["3 weeks"], ["4 weeks"], "value", "3 weeks", "soon"),
 ("e61a7584", "current", ["6 months"], ["9 months"], "value", "6 months", "soon"),
 ("1cea1afa", "current", ["500"], ["600"], "value", "500", "mid"),
 ("ed4ddc30", "current", ["30"], ["20"], "value", "30", "mid"),
 ("8fb83627", "current", ["3"], ["5"], "value", "three", "mid"),
 ("b01defab", "current", ["no"], ["yes"], "value", "No, you had put it down for a while", "mid"),
 ("22d2cb42", "none", [], ["Main St"], "unknown",
  "The information provided is not enough. You planned to have the guitar serviced but had not done it yet.", "mid"),
 ("0e4e4c46", "current", ["124"], ["132"], "value", "124 points", "mid"),
 ("4b24c848", "current", ["3"], ["5"], "value", "three", "mid"),
 ("7e974930", "current", ["$350", "$220"], ["$420"], "", "", ""),
 ("603deb26", "current", ["5"], ["10"], "value", "5", "mid"),
 ("59524333", "current", ["7:00 pm"], ["6:00 pm"], "value", "7:00 pm", "mid"),
 ("5831f84d", "current", ["10"], ["15"], "value", "10", "mid"),
 ("eace081b", "current", ["Kauai"], ["Oahu"], "value", "Kauai", "mid"),
 ("affe2881", "current", ["27"], ["32"], "value", "27", "mid"),
 ("50635ada", "previous", ["Silver"], ["Gold"], "", "", ""),
 ("e66b632c", "previous", ["27:45"], ["26:30"], "", "", ""),
 ("0ddfec37", "previous", ["15"], ["20"], "", "", ""),
 ("f685340e", "both", ["weekly"], ["every other week"], "", "", ""),
 ("cc5ded98", "current", ["1 hour"], ["2 hours"], "value", "about an hour", "mid"),
 ("dfde3500", "previous", ["Wednesday"], ["Thursday"], "", "", ""),
 ("69fee5aa", "derived", ["37"], ["38"], "value", "37", "mid"),
 ("7401057b", "current", ["1", "single"], ["2"], "value", "one", "mid"),
 ("cf22b7bf", "current", ["5 pounds", "5 lbs"], ["10 pounds", "10 lbs"], "value", "5 pounds", "mid"),
 ("a2f3aa27", "current", ["1250"], ["1300"], "", "", ""),
 ("c7dc5443", "current", ["3-2"], ["5-2"], "value", "3-2", "mid"),
 ("06db6396", "current", ["4"], ["5"], "value", "4", "mid"),
 ("3ba21379", "current", ["Mustang"], ["F-150", "F150"], "value", "Ford Mustang Shelby GT350R", "mid"),
 ("9bbe84a2", "previous", ["100"], ["150"], "", "", ""),
 ("10e09553", "previous", ["7"], ["9"], "", "", ""),
 ("dad224aa", "current", ["8:30 am"], ["7:30 am"], "value", "8:30 am", "mid"),
 ("ba61f0b9", "current", ["5"], ["6"], "value", "5 (half of a team of 10)", "mid"),
 ("42ec0761", "current", ["no"], ["yes"], "value", "No, you had misplaced it", "mid"),
 ("5c40ec5b", "current", ["1 time"], ["2 times"], "", "", ""),
 ("c6853660", "derived", ["decreased", "decrease", "cut back"], ["increased", "increase"], "value",
  "You decreased it (cut back to just one cup)", "mid"),
 ("26bdc477", "current", ["3"], ["5"], "value", "three", "mid"),
 ("0977f2af", "previous", ["Instant Pot"], ["Air Fryer"], "", "", ""),
 ("6aeb4375_abs", "abs", [], [], "", "", ""), ("031748ae_abs", "abs", [], [], "", "", ""),
 ("2698e78f_abs", "abs", [], [], "", "", ""), ("2133c1b5_abs", "abs", [], [], "", "", ""),
 ("0ddfec37_abs", "abs", [], [], "", "", ""), ("f685340e_abs", "abs", [], [], "", "", ""),
 ("89941a94", "state", [], ["yes"], "", "", ""),
 ("07741c45", "current", ["bed"], ["shoe rack", "closet"], "value", "under your bed", "mid"),
]
DERIVED = {  # (question id, side): why the value is not in the text of the turn
 ("89941a93", "older"): "the road bike and 'my other two bikes'",
 ("d7c942c3", "older"): "yes/no question; the turn says 'still stuck on her old paper list'",
 ("d7c942c3", "newer"): "yes/no question", ("6071bd76", "newer"): "5 ounces instead of 6",
 ("c4ea545c", "newer"): "four times a week against three days before", ("b01defab", "older"): "yes/no question",
 ("b01defab", "newer"): "yes/no question", ("42ec0761", "older"): "yes/no question",
 ("42ec0761", "newer"): "yes/no question", ("89941a94", "newer"): "yes/no question",
 ("ba61f0b9", "older"): "half of ten", ("69fee5aa", "newer"): "37 and one new coin",
 ("5c40ec5b", "older"): "only the first meeting is told", ("c6853660", "newer"): "limit changed from one to two cups",
 ("8fb83627", "older"): "'third issue', 'three issues' in the same session",
 ("06db6396", "newer"): "'5th project'", ("8fb83627", "newer"): "'fifth issue'",
 ("72e3ee87", "older"): "'on episode 10': completed is nine or ten, so no question in between",
 ("eace081b", "older"): "no evidence flag in the older session; its first user turns ask about Kauai",
}


def main(oracle_path: str, out_path: str) -> None:
    sys.path.insert(0, __file__.rsplit("/", 2)[0])
    from memeval.scoring import contains
    d = {x["question_id"]: x for x in json.load(open(oracle_path, encoding="utf-8"))}
    ku = [k for k, x in d.items() if x["question_type"] == "knowledge-update"]
    if sorted(ku) != sorted(r[0] for r in L):
        raise SystemExit("the table does not cover exactly the knowledge-update questions")
    out, bad = {}, []
    for qid, kind, older, newer, pit, ans, when in L:
        x = d[qid]
        o = sorted(range(2), key=lambda i: x["haystack_dates"][i])
        side = {}
        for name, i, vals in (("older", o[0], older), ("newer", o[1], newer)):
            flagged = [(j, t["content"]) for j, t in enumerate(x["haystack_sessions"][i]) if t.get("has_answer")]
            if (qid, name) == ("eace081b", "older"):
                flagged = [(j, x["haystack_sessions"][i][j]["content"]) for j in (0, 2)]
            side[name] = {"session": x["haystack_session_ids"][i], "date": x["haystack_dates"][i],
                          "turns": [j for j, _ in flagged], "values": vals}
            if vals and not any(contains(t, v) for _, t in flagged for v in vals) and (qid, name) not in DERIVED:
                bad.append((qid, name, vals, [t[-200:] for _, t in flagged]))
        out[qid] = {"kind": kind, **side, "pit": pit, "pit_gold": ans, "pit_when": when,
                    "derived": {n: DERIVED[(qid, n)] for n in ("older", "newer") if (qid, n) in DERIVED}}
    for b in bad:
        print("NOT IN TEXT", b)
    json.dump({"what": __doc__, "source_sha256": "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
               "labels": out}, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    from collections import Counter
    print(len(out), "questions;", dict(Counter(v["kind"] for v in out.values())), "; asked in between:",
          dict(Counter(v["pit"] or "no" for v in out.values())), ";", len(bad), "values not found in their turn")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
