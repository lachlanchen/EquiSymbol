from copy import deepcopy
import numpy as np
import pytest
from research import paired_ink_grade as grade


def record(a, n, x, y):
    def method(success, slot):
        site = (slot, slot + 1)
        return dict(exact=bool(success), collision=False, site=site, ink=slot, picture=str(slot))

    return dict(
        article=a,
        uid=n,
        corpus="x",
        language="en",
        q="x",
        ordinal=n,
        allowed=[[1, 2], [2, 3]],
        links=0,
        scores={k: method(y, y) if k == "centre" else method(x, x) for k in grade.METHODS},
    )


def test_article_not_row_resampling():
    reps = 111
    a = [record("b", 0, 0, 1), record("b", 1, 0, 1), record("a", 2, 1, 0)]
    results = {}
    x = grade.describe(a, reps=reps, examples=results)["arms"]["raw"]
    assert x["exact"] == 1 and x["gains"] == 2 and x["losses"] == 1 and x["centre_delta"] == 1 / 3
    assert results["raw"] == dict(gain=0, loss=2)
    rng = np.random.Generator(np.random.PCG64(604208))
    expected = []
    for i in range(reps):
        u = [-1] if rng.integers(2) == 0 else [1, 1]
        v = [-1] if rng.integers(2) == 0 else [1, 1]
        expected.append(np.mean(u + v))
    z = np.array([[1], [1], [-1]])
    actual = np.concatenate(list(grade.draw(z, ["b", "b", "a"], reps))).ravel()
    assert np.array_equal(actual, expected)
    assert np.allclose(np.percentile(expected, [2.5, 97.5]), x["interval"])


def test_multiple_locations_and_joint():
    a = [record("v", 0, 0, 1), record("v", 1, 0, 1)]
    b = deepcopy(a)
    b[0]["scores"]["centre"].update(ink=2, picture="2", site=(2, 3))
    b[1] = record("v", 1, 0, 0)
    y = grade.describe(a, b, reps=10)
    assert y["arms"]["centre"]["exact"] == 1 and y["arms"]["centre"]["same_correct_address"] == 0
    assert y["arms"]["raw"]["gains"] == 1 and y["arms"]["raw"]["address_differences"] == 2
    b.reverse()
    with pytest.raises(AssertionError):
        grade.describe(a, b, reps=20)
