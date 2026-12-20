import numpy as np
import pytest
from research.reading_ahead.recount import labels, gram_counts, trace
from research.visual_dialogue.grade import chrf
from research.reading_ahead.measure import interval


def test_label_edges():
    assert labels(dict(text="水 \n 火", stop="close"), "reading", ["水火"]) == (
        True,
        True,
        1.0,
    )
    assert labels(dict(text="Ａ", stop="stop"), "book", ["a"]) == (True, True, 1.0)
    assert labels(dict(text="Ａ", stop="stop"), "reading", ["a"]) == (True, False, 0.0)
    assert labels(dict(text="play", stop="limit"), "wmt22", ["play"]) == (
        False,
        False,
        0.0,
    )
    assert labels(dict(text="", stop="stop"), "book", [""]) == (True, False, 0.0)


def test_grams():
    for x in ("", "kitten", "a", "aa", "aabbb", "今天星期四", "abababab"):
        for y in (x, "b", "bcde", "aabbb", "今天星期日", "abab"):
            assert gram_counts(x, y) == pytest.approx(chrf(x, y), abs=2e-15)


def test_bootstrap():
    left = [1, 0, 0, 0, 1, 1, 1]
    for r in (left, [0, 1, 0, 0, 0, 1, 1], [0.23, 0.11, 0.1, 0, 1, 0.45, 0.02]):
        assert trace(left, r) == pytest.approx(
            interval(np.subtract(left, r)), abs=1e-15
        )
