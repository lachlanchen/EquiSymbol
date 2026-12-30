import pytest
import numpy as np
from research.paper_links.separation import evaluate


def measure(v, linked, gold):
    a = np.array(v)
    yes = np.ones(len(a), bool)
    yes[-1] = False
    order = sorted(range(len(a) - 1), key=lambda x: -v[x])
    return evaluate(a, np.asarray(linked, bool), yes, order, set(gold))


def test_probability_bound_and_zero_ties():
    u = measure([0, 0, 0, 0, 99], [0, 0, 0, 0, 1], [1, 3])
    assert u["upper"] == u["mass"] == 0.5 and u["lost"] == 1
    v = measure([0, 0, 0, 0, 99], [0, 0, 1, 0, 1], [1, 3])
    assert v["mass"] == 0.5 and v["upper"] == 2 / 3
    w = measure([0, -1.0, 0, 0.123, 0], [0, 1, 0, 1, 0], [1, 2])
    assert w["upper"] is None and w["detached_five"] == 2
    with pytest.raises(AssertionError):
        measure([0, 0.0000001, 0], [1, 0, 0], [1])


def test_first_five_exclusion():
    for j in (4, 5, 6):
        x = measure([0] + [1] * j + [-1, 0], [False] + [True] * j + [True, False], [0])
        assert x["sparse"] == (j >= 5)
        assert x["hit5"] == (j < 5)
        assert x["mass"] < x["upper"] == 1
        assert x["difference"] < 2.0e-15
