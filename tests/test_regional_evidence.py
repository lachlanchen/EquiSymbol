import itertools
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from equisymbol.visual_dialogue import regional_evidence as e, regional_learning as l


def test_exact_optimum_and_cost():
    rng = np.random.default_rng(22)
    for _ in range(180):
        a = rng.integers(0, 8, 5)
        a[0] += 1
        b = rng.integers(0, 8, 5)
        best, n, d, steps = l.best(a, b)
        assert steps <= 6
        q = n / d
        for subset in itertools.product((0, 1), repeat=5):
            m = np.array(subset, bool)
            i, u = a[m].sum(), a.sum() + b[m].sum()
            assert i * d <= n * u
            if i * d == n * u:
                assert not np.any(m & ~best)
            gap = np.maximum(a - q * b, 0).sum() - (a - q * b)[m].sum()
            assert np.isclose(gap, q * u - i)
    m, n, d, _ = l.best(np.array([3, 1]), np.array([2, 2]))
    assert m.all() and n * 2 == d


def test_projection():
    m = e.geometry((7, 11), (3, 2))
    assert np.array_equal(m, np.outer([4, 3, 4], [3, 4]))
    y = (m - 1) / m
    a, b, *_ = l.targets(y, (7, 11))
    assert np.array_equal(a, m - 1) and np.all(b == 1)
    with pytest.raises(ValueError):
        l.targets(y / 3.43, (7, 11))
    with pytest.raises(ValueError):
        l.targets(y * 0, (7, 11))
    with pytest.raises(ValueError):
        l.best(np.array([2**31]), np.array([1]))


def test_ratio():
    rng = np.random.default_rng(1223)
    for _ in range(80):
        p = rng.random((2, 3))
        m = rng.integers(1, 12, p.shape)
        take = e.estimated(m, p)

        def ratio(a):
            return (m * p)[a].sum() / ((m * p).sum() + (m * (1 - p))[a].sum())

        assert np.isclose(
            ratio(take),
            max(
                ratio(np.array(b, bool).reshape(p.shape))
                for b in itertools.product([0, 1], repeat=p.size)
            ),
        )
    assert not e.estimated(m, p * 0).any()
    assert e.estimated(m, p * 0 + 1).all()
    with pytest.raises(ValueError):
        e.estimated(m, p * np.nan)


def test_neighbourhood_and_padding():
    hw = (2, 3)
    a = e.neighbours(hw, 10)
    assert np.allclose(a.sum(1), [1] * 6 + [0] * 4)
    assert np.allclose(a[0], [0.25, 0.25, 0, 0.25, 0.25, 0] + [0] * 4)
    x = np.random.default_rng(41).integers(-4, 5, (2, 6, 1152)).astype(np.float16)
    z, pos, valid, local = e.prepare(x, hw)
    zpad = torch.cat((z, torch.ones(1, 4, 1152)), dim=1)
    ppad = torch.cat((pos, torch.ones(1, 4, 5)), dim=1)
    vpad = torch.cat((valid, torch.zeros(1, 4, 1)), dim=1)
    net = e.Field(True)
    base = net(z, pos, valid, local)
    pad = net(zpad, ppad, vpad, torch.from_numpy(a)[None])
    assert torch.allclose(base, pad[:, :6], atol=1e-5)
    x[1] += 2
    assert torch.allclose(net(*e.prepare(x, hw)), base, atol=1e-5)


def test_matched_modes_and_restore(tmp_path):
    rng = np.random.default_rng(1224)
    hw = (2, 3)
    rows = [dict(size=(12, 8), grid=list(hw)) for _ in range(3)]
    examples = [
        (
            rng.normal(size=(2, 6, 1152)).astype(np.float16),
            rng.integers(1, 15, hw).astype(float) / 16,
        )
        for _ in rows
    ]
    d = l.Data.collect(rows, examples, torch.device("cpu"), {})
    base = np.vstack([x[1] for x, y in examples]).astype(np.float64)
    moments = d.moments()
    assert np.allclose(base.mean(0), moments[0], atol=1e-6)
    assert np.allclose(base.std(0), moments[1], atol=1e-6)
    starts, orders = set(), set()
    for mode in e.MODES:
        cost = mode.endswith("cost")
        assert torch.allclose(d.weights(cost).sum((1, 2)), torch.ones(3))
        net, log = l.train(d, mode, moments, epochs=1)
        starts.add(log["initial"])
        orders.add(log["order"])
        f = tmp_path / (mode + ".safetensors")
        save_file(net.state_dict(), f)
        restored = e.restore(f, mode)
        prepared = e.prepare(examples[0][0], hw)
        assert np.array_equal(
            e.logit(net, prepared, hw), e.logit(restored, prepared, hw)
        )
    assert len(starts) == len(orders) == 1
    assert l.rate(120, 2842) == 0.0015 and l.rate(2842, 2842) == 0.00005
