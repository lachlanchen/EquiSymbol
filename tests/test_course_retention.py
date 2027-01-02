import pytest
from research.shared_courses import retention as r


def test_clusters_of_unequal_sizes():
    v = r.interval([("a", 1, 0)] * 4 + [("b", 0, 1)])
    assert (v["low"], v["high"]) == (-1, 1)
    assert v["difference"] == -0.6 and v["groups"] == 2
    assert v["better"] == 1 and v["worse"] == 4
    assert v == r.interval([("a", 1, 0)] * 4 + [("b", 0, 1)])
    assert r.interval([("x", 0, 1), ("x", 1, 0)])["high"] == 0
    for invalid in [[], [(0, 0, float("nan"))], [(0, 0, 2)]]:
        with pytest.raises(ValueError):
            r.interval(invalid)


def test_comparison_has_no_large_course_weighting():
    rows = [
        dict(key=task, metric="ok", group=g, independent=dict(ok=p), shared=dict(ok=q))
        for task, g, p, q in [("x", 1, 1, 0), ("y", 1, 0, 1), ("y", 1, 0, 0)]
    ]
    d = r.comparison(rows)
    assert d["x"]["difference"] == -1 and d["y"]["difference"] == 0.5


def test_primary_and_safeguards():
    from collections import defaultdict

    def passing():
        return dict(difference=0.0, low=0.0)

    v = defaultdict(passing)
    assert r.decision(v, 0.95)["recommend"]
    assert not r.decision(v, 0.94)["recommend"]
    v["typeset/picture"]["low"] = -0.02001
    d = r.decision(v, 1)
    assert d["all_points"] and not d["all_intervals"] and not d["recommend"]
    v["typeset/picture"]["low"] = -0.02
    v["zh/typed/number"]["difference"] = -0.05
    assert r.decision(v, 0.95)["recommend"]
    v["zh/typed/number"]["difference"] = -0.06
    assert not r.decision(v, 0.95)["recommend"]


def test_task_recount_unequal_continuous_scores():
    from research.shared_courses import check

    v = [
        (u, x, y)
        for u, x, y in [
            ("a", 0.7, 0.81),
            ("a", 0.4, 0.5),
            ("b", 0.2, 0.23),
            ("c", 0.45, 0.17),
        ]
    ]
    rows = [
        dict(group=g, metric="score", independent=dict(score=x), shared=dict(score=y))
        for g, x, y in v
    ]
    assert check.independent(rows) == pytest.approx(r.interval(v), abs=1.0e-12)


def test_whole_field_screen():
    from research.shared_courses import screen

    assert screen.key("㍿ , A?") == screen.key("株式会社ａ")
    assert not screen.key("。")
    assert screen.content((9, 2, 5, 6, 4, 8), (9, 2), (4, 8)) == (5, 6)
    with pytest.raises(ValueError):
        screen.content((9, 2, 5, 6, 4, 9), (9, 2), (4, 8))
