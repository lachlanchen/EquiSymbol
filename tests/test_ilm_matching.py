from dataclasses import replace
import itertools
import numpy as np
import pytest
from radial.ilm import palette, matching


def toy():
    x = np.zeros((3, palette.WIDTH), np.uint8)
    x[np.arange(3), np.arange(3)] = 255
    w, info = palette.solve(x, x, np.arange(3))
    return palette.Palette.quantize(x, w), x


def test_partial():
    rng = np.random.default_rng(12)
    for n in range(0, 6):
        for k in range(n, 7):
            for r in range(10):
                x = rng.integers(-10, 11, size=(n, k))
                ans = matching.solve(x)
                values = sorted(
                    (
                        sum(int(x[i, j]) for i, j in enumerate(ix))
                        for ix in itertools.permutations(range(k), n)
                    ),
                    reverse=True,
                )
                assert values[0] == ans.total
                assert ans.gap == (None if len(values) < 2 else values[0] - values[1])
                with pytest.raises(ValueError):
                    replace(ans, total=ans.total + 1).check(x)


def test_ties_and_bounds():
    x = np.full((3, 4), matching.LIMIT, np.int64)
    m = matching.solve(x)
    assert m.gap == 0 and m.total == 3 * matching.LIMIT
    with pytest.raises(ValueError):
        replace(m, gap=3).check(x)
    with pytest.raises(ValueError):
        replace(m, choice=(0, 0, 0)).check(x)
    for bad in (x.T, x + 1, x.astype(float), x.astype("u8") * 3):
        with pytest.raises(ValueError):
            matching.solve(bad)


@pytest.mark.parametrize("mode", ["nearest", "align"])
def test_resolve(mode):
    p, x = toy()
    alias = x[0].copy()
    alias[1] = 200
    zero = x[1] * 0
    seq = np.stack([x[0], alias, alias, zero, x[2]])
    seq[:, -1] = np.arange(5)
    assert p.indices(seq, mode).tolist() == [0, 0, 0, -1, 2]
    for order in (np.arange(5), [2, 1, 3, 4, 0]):
        out, m = matching.collection(p, seq[order], mode)
        assert m.unique and len(m.fixed) == 2 and len(m.samples) == 3
        assert np.array_equal(out[:, :-2], np.stack([x[0], x[1], x[1], zero, x[2]])[order, :-2])
        assert np.array_equal(out[:, -2:], seq[order, -2:])
    with pytest.raises(ValueError):
        matching.collection(p, np.concatenate([x, alias[None]]), mode)
    zero[0] = 0
    assert not matching.collection(p, zero[None], mode)[0].any()
    assert np.array_equal(matching.collection(p, x, mode)[0], x)
