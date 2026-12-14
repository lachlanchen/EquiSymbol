"""Check finite pages, tied addresses and the scope of the computed bound."""

from fractions import Fraction
import numpy as np
import pytest

from research.verify_stream_glance import difference


def plane(vals):
    out = np.full((2, 96), -np.inf, np.float32)
    out[0, :2] = vals[:2]
    out[1, 0] = vals[2]
    return out


def test_sharp_ties_and_common_bias():
    ref = plane([1, 3, -2])
    assert difference(plane([101, 103, 98]), ref)["certified"]
    assert not difference(plane([3, 3, -2]), ref)["certified"]
    assert not difference(plane([3.0001, 3, -2]), ref)["certified"]
    assert not difference(plane([3, 3, -2]), plane([3, 3, -2]))["certified"]
    x = np.full((1, 96), -np.inf, np.float32)
    x[0, 0] = 42
    assert difference(x.copy(), x)["gap_lower"] is None
    x[0, 95] = 1
    with pytest.raises(ValueError):
        difference(x, x)


def test_bounds_vs_dyadic_arithmetic():
    rng = np.random.default_rng(981)
    for _ in range(350):
        a, b = rng.integers(0, 2**32, size=(2, 3), dtype=np.uint32).view(np.float32)
        if not np.isfinite([a, b]).all():
            continue
        r = difference(plane(b), plane(a))
        u, v = ([Fraction(float(x)) for x in y] for y in (a, b))
        err = [y - x for x, y in zip(u, v, strict=True)]
        assert r["spread_upper"] >= max(err) - min(err)
        s, t, _ = sorted(u, reverse=True)
        assert r["gap_lower"] <= s - t
        if r["certified"]:
            assert np.argmax(a) == np.argmax(b) and v.count(max(v)) == 1


def test_packing_at_every_supported_width():
    for n in range(1, 961):
        i = np.arange(n)
        for offset in (0, 2):
            blk, phase = np.divmod(i + offset, 4)
            assert np.array_equal(blk * 4 + phase - offset, i)
            assert not np.any(blk >= ((n + 3) // 4 + bool(offset)))
        # Compute all block pairs induced by the middle regrouping, including
        # the truncated final group. Include no artificial padding vertices.
        origin = i // 4
        at = (i + 2) // 4
        actual = {(int(a), int(a)) for a in origin}
        for a, b, s, t in zip(origin, origin[1:], at, at[1:]):
            if s == t:
                actual.update(((int(a), int(b)), (int(b), int(a))))
        assert actual == {
            (a, a + d)
            for a in range(int(origin[-1]) + 1)
            for d in (-1, 0, 1)
            if 0 <= a + d <= origin[-1]
        }
