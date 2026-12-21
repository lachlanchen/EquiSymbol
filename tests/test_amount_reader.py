from itertools import product
from math import exp, isclose

import numpy as np
import pytest
import torch
from equisymbol.visual_dialogue import occupancy as law


def enumerate_all(x, joint):
    r, k = x.shape
    ways = []
    totals = []
    marginal = np.zeros_like(x)
    mode = -np.inf
    for p in product(range(k), repeat=r):
        positive = [v for v in p if v]
        if joint and len(set(positive)) < len(positive):
            continue
        delta = sum(x[i, j] - x[i, 0] for i, j in enumerate(p))
        totals.append(exp(delta))
        ways.append(p)
        mode = max(mode, delta)
    Z = sum(totals)
    for prob, p in zip(totals, ways, strict=True):
        for i, j in enumerate(p):
            marginal[i, j] += prob / Z
    return np.log(Z), mode, marginal


@pytest.mark.parametrize("joint", [True, False])
def test_full(joint):
    rng = np.random.default_rng(1200429)
    for d in range(1, 6):
        for k in range(1, 5):
            a = rng.normal(0, 2.7, (4, d, k))
            a[0] *= 0
            a[1] = a[1].round()
            x = torch.tensor(a, requires_grad=True)
            site = law.solve(a, joint)
            z = law.log_total(x, joint)
            costs = law.loss(x, torch.tensor(site), joint)
            costs.sum().backward()
            for b, (m, p) in enumerate(zip(a, site, strict=True)):
                want, peak, prob = enumerate_all(m, joint)
                np.testing.assert_allclose(float(z[b]), want, atol=3e-13)
                np.testing.assert_allclose(float(costs[b]), want - peak, atol=3e-13)
                vector = np.eye(k)[p]
                np.testing.assert_allclose(x.grad[b].numpy(), prob - vector, atol=2e-13)
                assert isclose(
                    sum(m[i, j] - m[i, 0] for i, j in enumerate(p)), peak, abs_tol=2e-13
                )
            assert not site[0].any()
            offset = rng.normal(0, 5, (4, d, 1))
            y = law.loss(torch.tensor(a + offset), torch.tensor(site), joint)
            torch.testing.assert_close(y, costs, atol=2e-13, rtol=2e-13)


def test_both_need_the_same_word():
    x = np.log([[[1.0, 9.0, 8.0], [1.0, 7.0, 1.0]]])
    assert law.solve(x, False).tolist() == [[1, 1]]
    assert law.solve(x, True).tolist() == [[2, 1]]
    t = torch.tensor(x)
    assert law.loss(t, torch.tensor([[1, 1]])).isinf().all()
    assert law.loss(t, torch.tensor([[0, 0]])).isfinite().all()
    assert torch.all(law.log_total(t) < law.log_total(t, False))


def test_extreme():
    raw = torch.tensor(
        [[[40.0, -512.0, 1000.0], [0.0, -1.0, -99.0]]], requires_grad=True
    )
    score = law.loss(raw, torch.tensor([[2, 0]]))
    assert score.isfinite().all()
    score.sum().backward()
    assert raw.grad.isfinite().all()
    for m in (0, -3, 15):
        with pytest.raises(ValueError):
            law.edges(m)
    with pytest.raises(ValueError):
        law.solve([[[np.inf, 0.0]]])
