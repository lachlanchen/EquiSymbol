from research.grade_stream_phrase import ARMS, summary, combine
import pytest


def synthetic():
    return [
        dict(
            group=i,
            scores={k: dict(title=v) for k, v in zip(ARMS, values)},
            i=i,
            route="first",
            language="en",
        )
        for i, values in enumerate([(1, 0, 1), (0, 0, 1), (1, 0, 0)])
    ]


def test_counts_and_clusters():
    x = synthetic()
    a = summary(x)["title"]
    assert a["hits"] == dict(spell=2, ink=0, varied=2)
    assert a["versus"]["spell"]["gain"] == 1 and a["versus"]["spell"]["loss"] == 1
    with pytest.raises(AssertionError):
        summary(x + [x[0]])


def test_double_requires_both():
    a = synthetic()
    b = synthetic()
    b[0]["scores"]["varied"]["title"] = 0
    panel = []
    for pre in ("", "prior-"):
        for side, records in (("first", a), ("last", b)):
            panel.extend(r | dict(route=pre + side) for r in records)
    totals = combine(panel)
    assert totals["both"]["all"]["title"]["hits"]["varied"] == 1
    assert totals["prior-both"]["all"]["title"]["hits"]["varied"] == 1
