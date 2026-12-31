from math import log
from research.crossed_lessons.assignment import comparison


def test_invariance():
    d = comparison(4, 1, 4, 1)
    assert d["first_margin"] == 1 and not d["second_margin"]
    assert d["center"] == log(2) and not d["below_bit"]
    assert d["penalty"] > 0
    assert comparison(0, 0, 0, 0)["penalty"] == 0


def test_strip_response_vs_pair():
    assert comparison(4, 3, -2, -1)["four"] == 1
    d = comparison(5, 13, 9, 1)
    assert d["both"] == d["below_bit"] == 1
    assert d["per_question"] == d["four"] == 0
    assert d["intact"] == d["switched"] and d["penalty"] == 0
    assert comparison(3, 3, 2, 2)["per_question"] == 1
    assert not comparison(3, 3, 2, 2)["four"]
