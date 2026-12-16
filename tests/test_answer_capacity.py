"""Reachability of an answer when both predictive directions are free."""

import numpy as np
import pytest
from research.answer_prediction.capacity import Field, W, scaled, judge, certificate


def example(level=5):
    b = np.full(3 * W, -np.inf, np.float32)
    b[0] = 0
    b[W] = b[2 * W] = level
    keys = np.zeros((3, 2, 32), np.float32)
    keys[0, 0, 0] = 1
    keys[1, 0, 1] = 1
    keys[2, 0, 1] = -1
    keys[:, 1, 2] = 1
    return b, keys


def test_obstruction_without_any_single_rival():
    b, k = example()
    assert not certificate(b, k, 0, {W: 1})
    assert not certificate(b, k, 0, {2 * W: 1})
    assert certificate(b, k, 0, {W: 1, 2 * W: 1})
    result = judge(b, k, [0], W)
    assert result["excluded"] and result["mixture_only"] and not result["single"]
    assert result["occurrences"][0]["witness"] == [[W, 1], [2 * W, 1]]


def test_no_credit_for_equalities_or_different_accepted_occurrences():
    b, k = example(4)
    tie = judge(b, k, [0], W)
    assert not tie["excluded"] and tie["unresolved"]
    assert not certificate(b, k, 0, {W: 1, 2 * W: 1})
    b[W] = b[2 * W] = np.nextafter(np.float32(4), np.float32(5))
    assert certificate(b, k, 0, {W: 1, 2 * W: 1})
    b[W] = 7
    assert certificate(b, k, 0, {W: 1})
    assert judge(b, k, [0], W)["single"]
    answer = judge(b, k, [0, W], W)
    assert answer["correct"] and not answer["excluded"]


def test_ideal_solution_is_not_current_accuracy():
    b, k = example(3)
    report = judge(b, k, [0], W)
    assert report["ideal_recovers"] and not report["correct"] and not report["unresolved"]
    b[W] = 4.5
    b[2 * W] = 0.1
    report = judge(b, k, [0], W)
    assert not report["ideal_recovers"] and report["numerical_solution"]


def test_both_endpoints_and_denominators():
    b, k = example(0)
    k[0, 1, 2] = -1
    b[W] = 13
    # Need to clear 4*(2+sqrt(2)) for W. The last mark changes for [0,2).
    assert not certificate(b, k, 0, {W: 1})
    b[1] = 0
    assert certificate(b, k, 1, {W: 1})
    b[W] = 14
    assert certificate(b, k, 0, {W: 1}) and scaled(np.float32(1.0)) == 1 << 149
    assert scaled(np.nextafter(np.float32(0.0), np.float32(1.0))) == 1
    for weights in ({W: -1}, {W: 1.5}, {W - 1: 1}, {}):
        with pytest.raises(ValueError):
            certificate(b, k, 0, weights)


def test_random_singleton_form_against_dense_witnesses():
    rng = np.random.default_rng(86428)
    k = rng.standard_normal((11, 2, 32), dtype=np.float32)
    k /= np.linalg.norm(k, axis=2, keepdims=True)
    b = rng.standard_normal(11 * W, dtype=np.float32) * 9
    b[(np.arange(11)[:, None] + np.arange(W) >= 11).ravel()] = -np.inf
    f = Field(b, k)
    for _ in range(100):
        g, i, j = map(int, rng.choice(f.legal, size=3, replace=False))
        li = f.origins(i)
        lj = f.origins(j)
        lg = f.origins(g)
        m = 3 * float(b[i]) + float(b[j]) - 4 * float(b[g])
        radius = 4 * sum(
            np.linalg.norm(4 * g0 - 3 * i0 - j0) for g0, i0, j0 in zip(lg, li, lj, strict=True)
        )
        assert abs(m - radius) > 1e-7 and certificate(b, k, g, {i: 3, j: 1}) == bool(m > radius)
