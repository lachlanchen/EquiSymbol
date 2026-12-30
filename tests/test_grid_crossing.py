"""Check practice and target order without fitting or using any real labels."""

import numpy as np
import pytest
from research.grid_crossing import learn as a


def test_coverage():
    count = 247099
    fake = np.zeros((count, 5), dtype="<i4")
    fake[:, 1] = np.arange(count) % 7853 + 1
    address, y = a.practice(fake)
    assert address.shape == y.shape == (16, 10296, 24)
    assert np.array_equal(y, fake[address - a.g.SIZE, 1])
    for row in address:
        v = row.ravel() - a.g.SIZE
        assert np.array_equal(v[:5], v[-5:])
        assert np.array_equal(np.sort(v[:-5]), np.arange(count))
    assert not np.array_equal(address[0], address[-1])
    assert np.array_equal(a.practice(fake)[0], address)
    with pytest.raises(ValueError):
        a.practice(fake[1:])


def test_matched_labels():
    y = np.zeros((96, 29), dtype="<i4")
    y[:, 0] = 24
    value = np.arange(10296)[:, None].repeat(24, axis=1) + 1
    ids = np.arange(48) + 10292
    z = a.replace(y.copy(), ids, value)
    assert np.array_equal(y[:48], z[:48]) and np.array_equal(y[:, 0], z[:, 0])
    assert not z[52:, 1:].any() and not z[:, 25:].any()
    assert np.array_equal(z[48:52, 1:25], value[-4:])
    assert np.array_equal(a.replace(y.copy(), ids + 100, value), y)
