import pytest
from research.reading_ahead import measure as m


def test_complete_pairs_and_ties():
    cases = []
    for i in range(8):
        hit = m.grade.rate(
            dict(text="5", valid=True, stop="close", visible="a", feedback=[1], size=1),
            {"task": "reading"},
            ["5"],
        )
        miss = {**hit, "exact": False, "score": 0.0}
        cases.append(
            dict(
                family=i // 2,
                task="reading",
                scores={
                    arm: dict(
                        photograph=hit if arm == "forecast" or i % 2 == 0 else miss,
                        replacement=miss,
                    )
                    for arm in m.READERS
                },
            )
        )
    r = m.unit(cases)
    assert r["families"] == 4 and r["metrics"]["small"]["photograph"]["exact"] == 4
    assert r["paired"]["forecast-small/photograph"]["lower"] == 1.0
    assert r["paired"]["small/photograph-replacement"]["ties"] == 4
    with pytest.raises(ValueError):
        m.unit(cases[:-1])


def test_strict_comparison():
    x = {"paired": {"forecast-small/photograph": {"lower": 0.0}}}
    cases = {k: x for k in ["book", "reading", "wmt22/zh-en", "wmt22/en-zh"]}
    assert m.decide(cases, "forecast", "small", -0.05)["passed"]
    assert not m.decide(cases, "forecast", "small", 0.0)["passed"]
