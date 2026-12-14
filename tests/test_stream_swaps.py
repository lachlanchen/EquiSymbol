"""Exchanging two anonymous drawings without leaking a training answer."""

import numpy as np
from research import reserve_stream_swaps as data


def test_print_pair():
    page = [1, 2, 2, 3, 4, 1, 5]
    b = [8, 5, 5, 9, 7, 8, 6]
    a = ([1, 10], page, 1, 2)
    assert data.packet(a, ([9, 12], b, 4, 1)) == ([1, 10], [3, 12], page, 1, 2, 4, 1)
    assert data.packet(a, ([8, 10], b, 4, 1)) == "same"
    assert data.packet(a, ([9, 3], b, 4, 1)) == "collision"
    assert data.packet(a, ([9, 12], b, 2, 1)) == "intersect"
    assert data.packet(a, ([9, 12], b, 0, 1)) == "stated"
    assert data.packet(a, ([9, 5, 5], b, 4, 1)) == "stated"
    assert data.packet(a, ([9, 12], b[:-1] + [8], 4, 1)) == "shape"
    assert data.packet(a, ([9, 12], b[:2] + [6] + b[3:], 4, 1)) == "shape"


def test_palette():
    images = np.zeros((6, 256), "u1")
    images[:, 0] = [0, 1, 2, 2, 3, 4]
    bank = (images[[0, 1]].astype("f") / 255).astype("f2")
    keep, report = data.unique(images, [bank])
    assert list(keep) == [4, 5]
    assert report == dict(total=6, distinct=5, printed=2, repeated=1, blank=1, available=2)
