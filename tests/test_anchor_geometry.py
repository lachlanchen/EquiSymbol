"""Exhaustive checks of the physical ceiling independent of predicted addresses."""

import itertools

import numpy as np
from research.visual_anchors.geometry import arrivals, reachable, sole_center
from research.answer_transfer.printer import Position
from research.answer_transfer.verify import crop_coverage


def test_blank_plus_overlap():
    leaf = np.array([[1, 5, 4, 1]], np.uint8)
    positions = [
        Position(2, 3, leaf, (4, 3)),
        Position(3, 3, leaf, (5, 3)),
        Position(9, 3, np.empty((0, 0), dtype=np.uint8), (9, 3)),
    ]
    rectangles = [(2, 3, 3, 4), (2, 3, 3, 4), (3, 3, 4, 4), (4, 3, 5, 4), (9, 3, 10, 4)]
    field = arrivals(positions, rectangles)
    assert field[0].tolist() == [3, 4, 6]
    assert reachable(field, {0, 1}, [(0, 1)]) == [0, 3, 0, 1]
    assert reachable(field, {0, 1}, [(0, 1)], limit=1) is None
    assert sole_center(positions, rectangles) == [-1, -1, -1, 0, 2]
    assert reachable(arrivals(positions, []), {0, 1}, [(0, 1)]) is None


def test_random_all_intervals():
    rng = np.random.default_rng(30718)
    count = 0
    for _ in range(48):
        positions = [
            Position(int(j * 3), 2, rng.integers(1, 256, (4, 5), dtype=np.uint8), (2 + j * 3, 4))
            for j in range(5)
        ]
        boxes = []
        for _ in range(7):
            x = int(rng.integers(0, 16))
            y = int(rng.integers(0, 6))
            boxes.append((x, y, int(rng.integers(x + 1, 18)), int(rng.integers(y + 1, 8))))
        rectangles = [boxes[0]] + boxes
        a = arrivals(positions, rectangles)
        sets = {}
        for i, j in itertools.combinations(range(9), 2):
            seen = crop_coverage((18, 8), positions, rectangles[i:j])
            assert np.flatnonzero(a[i] <= j).tolist() == seen
            sets[i, j] = seen
            count += 1
        for lo, hi in itertools.combinations(range(6), 2):
            for limit in (1, 3, 8):
                hit = reachable(a, range(5), [(lo, hi)], limit)
                legal = [
                    (i, j) for (i, j), s in sets.items() if j - i <= limit and s == list(range(lo, hi))
                ]
                assert hit == ([*legal[0], lo, hi] if legal else None)
    assert count == 1728
