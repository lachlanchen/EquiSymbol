"""Adversarial checks for aligned-softmax certificates against a decimal oracle."""

from decimal import Decimal, localcontext
import itertools
import numpy as np
import pytest
from radial import stream_print_stability as theory


def test_encloses_exp_including_grid_and_exponent_boundaries():
    rng = np.random.Generator(np.random.PCG64(58))
    with localcontext() as ctx:
        ctx.prec = 80
        tiny = np.nextafter(np.float32(0), np.float32(1))
        grids = np.array(
            [k * (2 / theory.N) for k in (0, 1, 65534, 65535, 65536, 65537, theory.LIM - 1, theory.LIM)],
            dtype="f",
        )
        for v in [
            np.r_[grids, 64.0, 128.0, 20000.0, 900.0],
            np.array([-tiny, tiny, 0.0, -tiny, 1e-24, -1e-7, -1.0]),
            np.r_[0.0, -grids, -64.0, -64.0001, -65.0, -1e5],
            rng.normal(1, 40, size=3000),
            rng.uniform(-1.0, 0.0, size=3000),
            np.array([2**30, 0.0, -(2**30)]),
        ]:
            a = np.array(v, dtype="f")
            lo, hi = theory.bounds(a)
            maximum = Decimal(float(a.max()))
            for s, x, y in zip(a, lo, hi, strict=True):
                exact = ((Decimal(float(s)) - maximum) / 2).exp() * theory.UNIT
                assert Decimal(int(x)) <= exact <= Decimal(int(y))


def test_sharp_two_choice_reversal():
    x = np.array([3.0, 1.0, -np.inf], dtype="f")
    y = np.array([0.0, 0.0, -np.inf], dtype="f")
    near = theory.compare(x, x)
    boundary = theory.compare(x, y)
    assert near["same"] and near["certified"] and near["floor"] > near["ceiling"]
    assert boundary["same"] and not boundary["certified"]
    assert abs(boundary["hellinger_squared"] - boundary["ideal_threshold"]) < 2e-15
    y[1] = 0.01
    after = theory.compare(x, y)
    assert not after["same"] and not after["certified"]
    assert not theory.compare(np.array([0.0, 0.0], dtype="f"), np.array([1.0, 0.0], dtype="f"))[
        "certified"
    ]


def test_all_discrete_modes_and_long_uniform_support():
    grid = list(itertools.product([-5, 0, 2], repeat=3))
    n = 0
    for a, b in itertools.product(grid, repeat=2):
        result = theory.compare(np.array(a, dtype="f"), np.array(b, dtype="f"))
        if result["certified"]:
            n += 1
            assert np.argmax(a) == np.argmax(b)
            assert b.count(max(b)) == a.count(max(a)) == 1
            assert result["hellinger_squared"] < result["ideal_threshold"]
    assert n > 40
    a = np.zeros(theory.MAX, "f")
    assert not theory.compare(a, a)["certified"]
    a[0] = 100.0
    assert theory.compare(a, a)["certified"]


def test_invalid_support():
    v = np.array([0.0, 1.0], dtype="f")
    for y in ([np.nan, 1.0], [1.0, -np.inf], [0.0, np.inf], [], [-np.inf, -np.inf], [1e20, 1.0]):
        with pytest.raises(ValueError):
            theory.compare(v, np.array(y, dtype="f"))
    with pytest.raises(ValueError):
        theory.compare(v, v.astype("d"))
