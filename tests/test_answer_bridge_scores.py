"""No reader or real article is loaded by these assessment examples."""

from research.answer_bridge import check, grade, study as s


def record(first, second, shuffled, oracle, direct):
    def stored(v):
        if v is None:
            return dict(event=dict(response=None))
        return dict(
            event=dict(
                response=dict(output={"text": v, "packet": v}, operation="quote")
            )
        )

    v = dict(
        first=stored(first),
        via=stored(second),
        exchanged=stored(shuffled),
        oracle=stored(oracle),
        direct=stored(direct),
    )
    if first is None:
        v["via"] = dict(error="no_bridge")
    return grade.measure(v, ({"a"}, {"b"}))


def test_no_retroactive_credit():
    x = record("d", "b", None, "b", "c")["score"]
    assert x["via"] == x["bypassed"] == 1 and x["both"] == x["rescued"] == 0
    y = record(None, None, "b", "b", "b")["score"]
    assert y["both"] == y["via"] == 0 and y["no_second"] == y["rescued"] == 1


def test_decision_and_blocks():
    values = []
    for v in ("pictured", "typed"):
        for i in range(64):
            results = dict(
                incoming=record("b", "d", "b", "b", "b"),
                separate=record("a", "b", "c", "b", "c"),
                paired=record("a", "b", "d", "b", "b"),
            )
            if i % 9 == 0:
                results["paired"] = record("b", "b", "c", "b", "b")
            values.append(
                dict(i=i, pair=i // 2, view=v, structured=bool(i % 2), fields=results)
            )
    other = [
        dict(corpus=["en", "zh", "switch"][i % 3], hits=dict.fromkeys(s.ARMS, 1))
        for i in range(1656)
    ]
    v = grade.evaluate(values, other)
    assert check.check(values, v["scores"]) == 48
    assert (
        check.winner(v["retention"], v["scores"])
        == v["decision"]["choice"]
        == "separate"
    )
    for j in range(0, 165, 3):
        other[j]["hits"]["separate"] = 0
    v = grade.evaluate(values, other)
    assert v["decision"]["choice"] == "paired"
    for j in range(0, 165, 3):
        other[j]["hits"]["paired"] = 0
    v = grade.evaluate(values, other)
    assert (
        check.winner(v["retention"], v["scores"])
        == v["decision"]["choice"]
        == "incoming"
    )
