import numpy as np
from equisymbol.mixed_intervals import reader
from research.mixed_intervals import grade, reopen, check


def test_availability_whitespace_and_physical_limit():
    assert grade.attainable(list("甲  乙"), "甲乙")
    assert grade.attainable(list("９Kg"), "9Kg")
    assert not grade.attainable(list("甲\ufffc乙"), "甲乙")
    assert not grade.attainable(list("x" + " " * 127 + "y"), "xy")
    assert grade.attainable(list("x" + " " * 126 + "y"), "xy")


def test_interval_double_and_independent_score():
    rng = np.random.default_rng(7)
    for n in [1, 2, 8, 127, 128, 200]:
        v = rng.normal(size=(n, 3)).astype("f4")
        bias = rng.normal(size=128).astype("f4")
        chosen = reader.choose(v, bias)
        changed, diff, err = reopen.independent(v, bias.astype("f8"), chosen)
        assert not changed and diff == 0 and err < 1e-5


def test_recount_and_pairs():
    image = dict(positions=[10, 30], boxes=[{"key": 1}, {"key": 2}])
    q = dict(status="answered", text="\ufffc", interval=dict(start=30, stop=31))
    y = dict(ink=[dict(key=2)], answer="test")
    assert check.test_hit(q, image, y, True) == [1, 1]
    assert check.test_hit(q, image, y, False) == [0, 0]
    assert check.test_hit({**q, "text": "test "}, image, y, False) == [1, 0]
    assert check.test_hit(
        {**q, "interval": dict(start=10, stop=11)}, image, y, True
    ) == [0, 0]


def test_independent_clusters_agree():
    v = np.random.default_rng(3).integers(2, size=(10, 4, 5))
    q = [
        dict(
            family=str(i // 3),
            hits=[
                {a: [x, 0] for a, x in zip(grade.ARMS, arm, strict=True)} for arm in z
            ],
        )
        for i, z in enumerate(v)
    ]
    assert check.verify(v, [z["family"] for z in q], grade.paired(q))[0] < 1e-12
