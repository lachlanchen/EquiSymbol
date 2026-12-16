import numpy as np
from itertools import product
import pytest

from research.open_page.rank import minor, determinant, PRIME


def test_signed_minors():
    for vals in product([-1, 0, 1], repeat=4):
        u, v, w, z = vals
        assert determinant(np.array(vals).reshape(2, 2)) == (u * z - v * w) % PRIME
    assert determinant(np.zeros((0, 0))) == 1


def test_measurement_space():
    for d in (1, 2, 256):
        x = np.eye(d + 1, d, dtype="f2")
        x[0, 0] = np.float16(2**-24)
        q = minor(x)
        assert q["rank_at_least"] == q["rank_at_most"] == d and q["determinant"] > 0
        x[:] = x[0]
        assert minor(x)["rank_at_least"] == 0
    assert minor(np.array([[1, 2], [3, 6], [1, 2], [0, 0]], "f2"))["rank_at_least"] == 1


def test_prime_and_odd_values():
    for y in [np.float16(65504), np.float16(0.00001), np.float16(2**-24)]:
        mat = np.array([[-y], [0], [y]], "f2")
        assert minor(mat)["rank_at_least"] == 1
    with pytest.raises(ValueError):
        minor(np.eye(2, dtype="f4"))
    with pytest.raises(ValueError):
        minor(np.array([[np.nan]], "f2"))
