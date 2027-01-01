"""Recover finite pen examples before rounding, with an arbitrary stencil at each pixel."""

from fractions import Fraction
from itertools import product


def expand(x, amount, windows):
    return tuple(
        (1 - a) * v + a * max(x[k] for k in window)
        for v, a, window in zip(x, amount, windows, strict=True)
    )


def reconstruct(y, amount, windows):
    # Prioritize a tight upper bound, which changes as more neighbours become known.
    pending = set(range(len(y)))
    bounds = list(y)
    while pending:
        at = max(pending, key=bounds.__getitem__)
        pending.remove(at)
        for j in pending:
            if at in windows[j]:
                b = (y[j] - amount[j] * bounds[at]) / (1 - amount[j])
                bounds[j] = min(bounds[j], b)
    return tuple(bounds)


def test_exact_recovery():
    weights = (Fraction(0), Fraction(1, 3), Fraction(91, 100))
    windows = ((0, 1, 2), (1, 3), (2, 3, 1), (0, 3))
    for amount in product(weights, repeat=4):
        for x in product(range(3), repeat=4):
            y = expand(x, amount, windows)
            assert reconstruct(y, amount, windows) == x
            assert min(x) <= min(y) <= max(y) == max(x)


def test_rounding_and_unknown_pressure():
    windows = ((0, 1), (0, 1))
    a = expand((0, 1), [Fraction(3, 4)] * 2, windows)
    b = expand((1, 1), [Fraction(3, 4)] * 2, windows)
    assert a != b and tuple(map(round, a)) == tuple(map(round, b))
    assert expand((0, 4), [Fraction(3, 4)] * 2, windows) == expand(
        (2, 4), [Fraction(1, 2)] * 2, windows
    )


def test_full_weight_can_collapse():
    windows = ((0, 1), (0, 1))
    assert expand((1, 0), (1, 1), windows) == expand((0, 1), (1, 1), windows)
