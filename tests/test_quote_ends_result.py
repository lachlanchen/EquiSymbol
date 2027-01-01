from research.quote_ends import grade, verify, emit
from research.quote_ends.study import ARMS


def trial(i):
    gold = [{"name"}, {"june"}]
    words = {}
    for op in emit.ACTIONS:
        words[op] = {}
        for key in ("incoming", "ends"):
            answer = dict(
                first="Name",
                via="Jun" if key == "incoming" else "June",
                direct="May",
                bare="May",
                exchanged="May",
            )[op]
            words[op][key] = {
                "event": {
                    "response": {
                        "operation": "quote",
                        "output": {"text": answer, "packet": answer},
                    }
                }
            }
    records = emit.named(words)
    fields = {k: grade.one(records, k, gold, {"may"}) for k in ARMS}
    extent = {
        k: grade.extent(
            records["via"][k]["event"]["response"]["output"]["text"], gold[1]
        )
        for k in ARMS
    }
    return dict(i=i, fields=fields, extent=extent)


def test_joint_results():
    rows = [trial(i) for i in range(96)]
    q = grade.summary(rows)
    assert q["extent"] == dict(ordinary=dict(substring=96), ends=dict(correct=96))
    pairs = [
        {a: (u["score"], u["actions"], r["extent"][a]) for a, u in r["fields"].items()}
        for r in rows
    ]
    assert verify.independent(pairs, q) == 12
    test = {x + "_pictured": q for x in ("fresh", "wiki", "early", "second")}
    assert verify.approved(test) and grade.decision(test)["eligible"]
    for n in (94, 0):
        if n:
            test["fresh_pictured"] = grade.summary(rows[:n])
        else:
            test.pop("fresh_pictured")
        assert not verify.approved(test) and not grade.decision(test)["eligible"]


def test_no_automatic_credit():
    assert grade.extent("May to June", {"june"}) == "substring"
    assert grade.extent("May", {"june"}) == "other"
    assert grade.extent("Ｍａｙ", {"june", "may"}) == "correct"
    assert grade.extent(".", {"june"}) == "absent"
