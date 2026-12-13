"""Compare every trained-rule candidate to a scalar scan at pixel boundaries."""

import numpy as np
import pytest

from radial.stream_ink_edges import RULES, PADS, pixels, refit, sweep


def one(dark, box, rule, i):
    start, end = box[1 - i % 2], box[3 - i % 2]
    field = dark.T if i % 2 == 0 else dark
    center = (box[i % 2] + box[2 + i % 2]) // 2
    lo, hi = (0, center) if i < 2 else (center + 1, len(field))
    edge = box[i] + (1 if i >= 2 else -1) * pixels(rule[i % 2], len(dark))
    pivot = max(lo, min(hi, edge))
    radius, weight = pixels(rule[2], len(dark)), rule[3]

    def value(k):
        n = 0
        for x in range(start, end):
            a = k > 0 and field[k - 1, x]
            b = k < len(field) and field[k, x]
            n += int(a or b) + 2 * int(a and b)
        return (k - pivot) ** 2 * (end - start) + n * weight * radius**2, abs(pivot - k), k

    return min(range(max(lo, pivot - radius), min(hi, pivot + radius) + 1), key=value)


def test_scalar():
    rng = np.random.default_rng(8591)
    data = rng.random((211, 145)) < 0.35
    for box in [(0, 0, 145, 211), (21, 20, 76, 23), (14, 7, 15, 8), (141, 204, 145, 211)]:
        outputs = sweep(data, box)
        for rule, result in zip(PADS + RULES, outputs, strict=True):
            assert result == tuple(one(data, box, rule, i) for i in range(4))


def test_move():
    sheet = np.full((1024, 300), 255, dtype=np.uint8)
    sheet[16:50, 35:226] = 0
    assert refit(sheet, (10, 10, 250, 48), (0, 0, 8, 1)) == (10, 10, 250, 51)
    assert refit(sheet, (10, 10, 250, 48), (0, 0, 0, 0)) == (10, 10, 250, 48)
    with pytest.raises(ValueError):
        refit(sheet, (10, 10, 250, 48), (0, 0, 9, 1))
    with pytest.raises(ValueError):
        refit(sheet, (10, 10, 310, 48), (0, 0, 8, 1))
