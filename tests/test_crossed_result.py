from copy import deepcopy
from research.crossed_lessons import grade, verify


def response(text):
    if not text:
        return dict(event=dict(response=None))
    return dict(
        event=dict(
            response=dict(
                output=dict(text=text, packet="ink" + text), operation="quote"
            )
        )
    )


def test_ambiguous_names_do_not_count_as_swaps():
    answers = {
        k: {"a": response(x)}
        for k, x in zip(
            grade.emit.ACTIONS, ("Author", "June", "June", None, "July"), strict=True
        )
    }
    truth = [{"author"}, {"june"}]
    t = grade.one(answers, "a", truth, {"june", "july"})["score"]
    assert t["both"] and t["exchanged"] and not t["strict"]
    answers["exchanged"]["a"] = response("July")
    t = grade.one(answers, "a", truth, {"june", "july"})["score"]
    assert t["donor"] and t["strict"]
    answers["first"]["a"] = {"error": "camera"}
    t = grade.one(answers, "a", truth, {"june", "july"})["score"]
    assert t["donor"] and t["via"] and not t["strict"]


def data(i):
    fields = {}
    for arm in ("incoming", "ordinary", "crossed"):
        first = "Max" if i != 1 else "Somebody"
        final = "Lam" if arm != "incoming" or i < 10 else "Brown"
        donor = "Okeke" if i < (64 if arm == "crossed" else 32) else None
        viewed = (first, final, donor, None, final)
        records = {
            k: {arm: response(x)}
            for k, x in zip(grade.emit.ACTIONS, viewed, strict=True)
        }
        fields[arm] = grade.one(records, arm, [{"max"}, {"lam"}], {"okeke"})
    return dict(i=i, fields=fields)


def test_decision_and_recount():
    rows = [data(i) for i in range(80)]
    table = grade.summary(rows)
    cases = [
        {k: (v["score"], v["actions"]) for k, v in r["fields"].items()} for r in rows
    ]
    assert verify.independent(cases, table) == 27
    assert table["table"]["crossed"]["pairs"]["strict"] == 31
    assert table["contrasts"]["crossed_ordinary_strict"]["wins"] == 16
    reports = {k + "_pictured": deepcopy(table) for k in ("wiki", "early", "second")}

    def policy(name):
        assert grade.decision(reports)["selected"] == verify.approved(reports) == name

    policy("crossed")
    original = reports["wiki_pictured"]["contrasts"]
    original["crossed_ordinary_both"]["ci"][0] = -0.03
    policy("crossed")
    original["crossed_ordinary_strict"]["ci"][0] = 0
    policy("ordinary")
    original["ordinary_via_direct"]["ci"][0] = -0.03
    policy("incoming")
    original["crossed_ordinary_strict"]["ci"][0] = 0.1
    past = reports["early_pictured"]["table"]
    past["incoming"]["both"] = 80
    past["crossed"]["both"] = 76
    policy("crossed")
    past["crossed"]["both"] = 75
    policy("incoming")
