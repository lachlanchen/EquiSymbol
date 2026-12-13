"""Compare exact pixel transport and oracle reachability with brute-force bitmap unions."""

from __future__ import annotations
import numpy as np
from research.stream_letter_coverage import Ink, candidates


def article(boxes, w, h):
    return dict(plane=[w, h], angle=0, deskew=0.0, layout=[[v] for v in boxes], reading=" " * len(boxes))


def test_boundaries():
    x = np.arange(40)
    y = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
    x = np.append(x, 11)
    y = np.append(y, 1)
    m = Ink(
        x,
        y,
        [1, 40],
        article(
            [[0, 0, 9, 1], [9, 0, 19, 1], [19, 0, 21, 1], None, [21, 0, 30, 1], [28, 0, 40, 1]], 40, 1
        ),
        4,
    )
    assert m.possible(m.target(1, 2)) == (1, 2)
    assert not m.possible(m.target(1, 2), True)
    assert m.possible(m.target(2, 3)) == (2, 5)
    assert np.array_equal(m.count(2, 6), [0, 1, 10, 10])
    assert candidates("bbbbb", ["bbb", "bbbb"]) == [(0, 3), (0, 4), (1, 4), (1, 5), (2, 5)]


def test_exhaustive_coverage():
    h, w = 5, 12
    rng = np.random.default_rng(1708)
    for i in range(50):
        text = rng.integers(0, 6, size=(h, w))
        text[0] = np.arange(w) % 6
        turns = i % 4
        t = np.rot90(text, -turns)
        H, W = t.shape
        boxes = []
        for j in range(9):
            a, b = rng.integers([W, H])
            r, s = rng.integers([a + 1, b + 1], [W + 1, H + 1])
            boxes.append([a, b, r, s] if j != 2 else None)
        row = article(boxes, W, H)
        row["angle"] = turns
        ink = Ink(np.arange(w * h), text.ravel(), [h, w], row, 6)
        expected = {}
        for first in range(len(boxes)):
            selected = np.zeros((H, W), bool)
            for j in range(first, len(boxes)):
                if boxes[j] is not None:
                    a, b, r, s = boxes[j]
                    selected[b:s, a:r] = True
                expected[first, j + 1] = np.bincount(t[selected], minlength=6)
                assert np.array_equal(ink.count(first, j + 1), expected[first, j + 1])
        den = np.bincount(t.ravel())
        for target in (np.array([True] * 6), np.array([False, True, True, False, False, False])):
            for strict in (False, True):
                hits = [
                    k
                    for k, v in expected.items()
                    if np.max(abs(v / den - target.astype(int))) <= (1e-13 if strict else 0.1000001)
                ]
                actual = ink.possible(target, strict)
                assert (actual in hits) if hits else actual is None
