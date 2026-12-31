"""Trace boundaries belong to neither the optical alphabet nor the edit count."""

from collections import Counter

import numpy as np
import pytest

from equisymbol.reading_chain import Links
from research.reading_chain.seal import check_optical


def test_line_boundary_and_fixed_labels():
    edges = Links(8192, np.array([8194], np.int32), np.array([420], np.uint16))
    rows = np.array(
        [
            [3, 3, 3, 0, 0, 0, 0],
            [97, 97, 97, 0, 0, 0, 0],
            [99, 98, 99, 260, 20, 0, 0],
            [-1, 0, 0, 0, 0, 0, 0],
            [96, 96, 96, 0, 0, 0, 0],
            [-1, 0, 0, 0, 0, 0, 0],
        ],
        dtype="<i4",
    )
    counts = Counter()
    check_optical(rows.tobytes(), edges, 96, counts)
    assert counts == Counter(
        lines=2, positions=4, blocks=1, grid=2, forward_changes=1, forward_units=140
    )
    for i, j in [(0, 2), (1, 1), (2, 4), (3, 1), (4, 1), (5, 6)]:
        damaged = rows.copy()
        damaged[i, j] += 480
        with pytest.raises(AssertionError):
            check_optical(damaged.tobytes(), edges, 96, Counter())
