"""All protected digit distances and example exact ties."""
import numpy as np
import pytest


def test_every_digit_distance_and_each_adjacent_decoding_bisector():
    from radial.stream_edges import signs, balanced, restore

    rows = np.stack([balanced(signs(64, i)) for i in range(64)])
    assert all(restore(row, 64) == (i, 0) for i, row in enumerate(rows))
    assert (rows.sum(1) == 64).all() and ((rows[:, None] != rows).sum(2) == 64 * (1 - np.eye(64))).all()
    for i in range(64):
        x = rows[i].copy()
        j = np.flatnonzero(x != rows[(i + 1) % 64])[:32]
        x[j] ^= 1
        with pytest.raises(ValueError):
            restore(x, 64)
