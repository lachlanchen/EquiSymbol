from itertools import product
import math

import numpy as np
import pytest
import torch

from radial import form_order as order
from radial import form_selector as net
from radial import form_ink as fi


def test_legal_exhaustion():
    rng = np.random.default_rng(471)
    matrix = order.incidence()
    assert len(order.PLANS) == sum(math.perm(6, n) for n in range(7)) == 1957
    assert np.all(matrix.sum(axis=1) == np.array(list(map(len, order.PLANS))) + 1)
    solved = set()
    for _ in range(99):
        logp = order.log_probs(rng.normal(size=(7, 7)) * rng.uniform(0.1, 9))
        p, shortcut = order.solve(logp)
        expected, z = order.exhaustive(logp)
        solved.add(shortcut)
        assert expected == p
        assert z <= 1e-12
        score = matrix @ logp.flatten()
        assert abs(float(np.exp(score - z).sum()) - 1) < 1e-12
        assert order.RANK[p.plan] == int(score.argmax())
    assert solved == {True, False}


def test_conditioning():
    weights = np.zeros((7, 7))
    logp = order.log_probs(weights)
    assert not order.greedy(logp).stop
    top, ok = order.solve(logp)
    assert ok and top.plan == ()
    weights[0, 0] = 6
    weights[1, 0] = 5
    weights[1, 2] = 4.9
    weights[2, -1] = 6
    logp = order.log_probs(weights)
    assert order.greedy(logp).plan == (0, 0)
    top, ok = order.solve(logp)
    assert not ok and top.plan == (0, 2)
    weights[0, 2] = 6
    weights[1, 2] = 5
    top, ok = order.solve(order.log_probs(weights))
    assert not ok and top.plan == (0, 2)


def test_prefix_mass_enumerated_remainder():
    lp = order.log_probs(np.random.default_rng(44).normal(size=(7, 7)))
    prefix = (3, 0, 2, 4)
    p = prefix + (6,)
    z = sum(lp[i, k] for i, k in enumerate(p))
    total = sum(
        math.exp(sum(lp[i, k] for i, k in enumerate(p + u))) for u in product(range(7), repeat=2)
    )
    assert total == pytest.approx(math.exp(z), rel=1e-12)


def test_pixels_permutation_stop_gradient():
    torch.manual_seed(75)
    torch.set_num_threads(1)
    model = net.Selector()
    count = sum(p.numel() for p in model.parameters())
    assert count <= 795000
    print("trainable", count)
    samples = fi.cells(fi.text_folio("马？"))
    x = net.average_ink(torch.from_numpy(fi.stack(samples).copy())).unsqueeze(0)
    keys = fi.cells(fi.text_folio(fi.TITLES))
    y = net.average_ink(torch.from_numpy(fi.stack(keys).copy()))
    m = torch.tensor([[1, 0, 1, 0, 1, 0]], dtype=torch.float32)
    p, s = model(x, torch.tensor([2]), y, m)
    assert p.size() == (1, 2) and s.size() == (1, 7, 7)
    assert torch.max(abs(s.mean(-1))) < 1e-6
    perm = [1, 4, 5, 3, 0, 2]
    p1, s1 = model(torch.cat((x, torch.randn((1, 10, 256))), 1), torch.tensor([2]), y[perm], m[:, perm])
    torch.testing.assert_close(p, p1[:, :2])
    torch.testing.assert_close(s[..., perm + [6]], s1)
    assert p1[0, 2:].max() < -1e4
    assert sorted(keys) == [keys[perm[i]] for i in order.orient([keys[k] for k in perm])]
    with pytest.raises(ValueError):
        order.orient([keys[0]] * 6)
    for joint in (False, True):
        model.zero_grad()
        h, c = net.loss(
            p,
            s,
            torch.tensor([0]),
            torch.tensor([[1, 2, 6, -1, -1, -1, -1]]),
            torch.tensor([order.RANK[(1, 2)]]),
            torch.tensor(order.incidence()),
            joint,
        )
        (h + c).backward(retain_graph=True)
        assert all(t.grad is not None and torch.all(torch.isfinite(t.grad)) for t in model.parameters())
        logp = order.log_probs(s.detach()[0])
        cost = -(logp[0, 1] + logp[1, 2] + logp[2, -1])
        if joint:
            cost += order.exhaustive(logp)[1]
        assert float(c) == pytest.approx(cost, abs=2e-6)
