from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product

import numpy as np

from research.reading_field import stability as s


def test_outward_integer_intervals():
    rnd = np.random.default_rng(110303)
    with localcontext() as ctx:
        ctx.prec = 80
        for m in (1, 2, 3, 251, 2**24, 2**55):
            for numerator in [
                0,
                1,
                m - 1,
                59 * m + 1,
                60 * m,
                *map(int, rnd.integers(0, 74 * m, size=250)),
            ]:
                a, b = s.exponential(numerator, m)
                p = Decimal(s.FIX) * (-Decimal(numerator) / m).exp()
                assert Decimal(a) <= p <= Decimal(b)
                assert (b - a) / s.FIX < 1.0e-9


def test_bound_includes_exact_coefficients_and_precisions():
    rng = np.random.default_rng(441)
    h, w = 2, 3
    for magnitude in (0.00001, 1.0, 40.0, 3000.0):
        array = rng.normal(size=(2, h * w, 19)).astype("f4") * np.float32(magnitude)
        array[0, 0, 0] = np.float32(2**-27)
        array[1, 1, 0] = np.float32(2**-24)
        theta = rng.normal(size=(2, 19)).astype("f4")
        estimate, denom, alg, rounding = s.approximate((h, w), array, theta)
        for matrix, bound in [(array, alg + rounding), (array.astype("f2"), alg)]:

            def inner(row, i):
                return sum(
                    Fraction(float(t)) * (Fraction(float(v)) - Fraction(float(u)))
                    for t, u, v in zip(row, matrix[0, i], matrix[1, i], strict=True)
                )

            for i in range(h * w):
                a, b = divmod(i, w)
                neighbours = [
                    j
                    for j in range(h * w)
                    if abs(a - j // w) <= 1 and abs(b - j % w) <= 1
                ]
                exact = (
                    inner(theta[0], i)
                    + inner(theta[1], i)
                    - sum(inner(theta[1], j) for j in neighbours) / len(neighbours)
                )
                assert abs(int(estimate[a, b]) - denom * exact) <= bound


def test_shared_peak_does_not_set_the_gap():
    # The shared peak cannot hurt a crop and help the rival simultaneously.
    z = np.array([[0, 10, 1, 0, 0]], dtype=np.int64)
    assert s.shield(z, 4, 1, (0, 1)) == (False, False)
    assert s.shield(z, 10, 1, (0, 1)) == (False, False)
    z = np.array([[0, 100, 5, 0, 0]], dtype=np.int64)
    assert s.shield(z, 10, 1, (0, 1)) == (False, True)
    assert s.shield(np.array([[1, 1]], dtype=np.int64), 4, 0, (0, 1)) == (False, False)


def test_exhaustive_adversaries():
    rng = np.random.default_rng(716)
    rivals = np.array(list(product((-1, 1), repeat=7)))
    for _ in range(120):
        z = rng.integers(-8, 8, size=7)
        m = np.exp(z / 5)
        r = (m[1:] + m[:-1]).argmax().item()
        direct, sharp = s.shield(z[None], 5, 1, (0, r))
        p = np.exp((z[None] + rivals) / 5)
        results = p[:, 1:] + p[:, :-1]
        ok = (results[:, r] > np.delete(results, r, axis=1).max(1) + 1.0e-11).all()
        assert sharp == ok and (not direct or sharp)
