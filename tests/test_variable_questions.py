import numpy as np
from equisymbol import number_places as g
from research.variable_questions import data, grade, check


def test_distinct_operands():
    values = list(g.scan("3 7 5"))
    assert data.equation("x=3+3", values) == "missing_quantities"
    assert data.equation("x=3-7", values) == "negative"
    assert data.equation("x=8", values) == "missing_quantity"
    k, a, b, y = data.equation("x= 7 - 3", values)
    assert (k, a, b, y) == (g.GAP, 3000000, 7000000, 4000000)


def test_prefer_two_different_calculations_without_equal_results():
    def r(i, k, y):
        return (dict(question=f"问{i}", index=i), [], (k, None, None, y))

    x = [r(0, g.READ, 4), r(1, g.TOTAL, 5), r(2, g.GAP, 5), r(3, g.GAP, 2)]
    assert data.choose(x) == (x[1], x[3])
    assert data.choose(x[:3]) == (x[0], x[1])
    assert data.choose(x[1:3]) is None


def test_cluster_interval_uses_actual_group_sizes():
    v = [0, 1, 1, 0, 1, 0]
    keys = [0, 1, 1, 1, 2, 3]
    x = np.array(v)
    y = np.zeros_like(x)
    sims = np.random.default_rng(grade.s.SEED).integers(0, 4, (10000, 4))
    report = grade.bootstrap(x, np.array(keys), sims)
    check.interval(keys, v, y, report)
    assert report["delta"] == 0.5 and report["gains"] == 3


def test_twin_does_not_count_a_repeated_response_twice():
    def item(i):
        return dict(
            i=i,
            mate=1 - i,
            group="x",
            kind="mixed",
            ocr=True,
            fields={
                k: dict(hit=1 - i, swapped=i, status="read", packet="same")
                for k in grade.s.ALL
            },
        )

    r = grade.summarize(grade.matched([item(0), item(1)]))
    assert r["retained"]["both"] == r["retained"]["moved"] == 0
    assert r["retained"]["stable"] == r["retained"]["hits"] == 1
