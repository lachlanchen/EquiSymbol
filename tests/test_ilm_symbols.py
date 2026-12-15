import numpy as np
import pytest
from equisymbol import code as c


def test_glyph_addresses():
    ids = np.arange(28561).reshape(169, 169)
    u = c.encode(ids)
    assert u.shape == (169, 169, 8)
    pos, d = c.decode(u)
    np.testing.assert_array_equal(pos, ids)
    assert d.max() == 0
    for a in range(8):
        for b in range(a):
            data = u.copy()
            data[..., a] = (data[..., a] + a + 1) % 13
            data[..., b] = (data[..., b] - b - 1) % 13
            addr, j = c.decode(data)
            np.testing.assert_array_equal(addr, ids)
            assert (j == 2).all()


def test_reserved_and_malformed():
    assert tuple(map(int, c.decode(c.encode(27001), size=27001))) == (-1, -1)
    for bad in (-1, False, 1.0, 28561, [0, "a"]):
        with pytest.raises(ValueError):
            c.encode(bad)
    for bad in (1, [], [2] * 7, [13] * 8, [1.0] * 8):
        with pytest.raises(ValueError):
            c.decode(bad)
