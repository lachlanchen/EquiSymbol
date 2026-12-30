from itertools import product
from math import exp, log, expm1
import numpy as np
import pytest
import torch
from equisymbol import set_reading as sets
from equisymbol.window_reader import Reading
from research.answer_sets.sources import occurrences, runs


def tiny(b, a, y=(0, 1, 0, 1), counts=2):
    out = Reading(b, a, b[:, :2])
    nll, _ = sets.set_loss(
        out,
        torch.tensor([0.25, 0.75, 1.0], dtype=torch.double).log(),
        torch.tensor([[0, 1], [2, -1]]),
        torch.tensor([[0, 1], [0, 1], [-1, -1]]),
        torch.tensor([list(y[:2]), list(y[2:]), [-1, -1]]),
        counts,
        torch.tensor([0, 1]),
    )
    return nll


def test_exact_loss_and_gradient():
    b = torch.tensor(
        [[-0.6, 0.2, 0.1], [-0.9, 0.1, 0.4], [0.3, -0.2, -0.1]],
        dtype=torch.double,
        requires_grad=True,
    )
    a = torch.tensor([0.2, -1.0, 0.4], dtype=torch.double, requires_grad=True)
    rates = torch.nn.functional.softplus(a) * a.new_tensor([0.25, 0.75, 1.0])
    p = -np.expm1(-(rates[:2, None] * b[:2].softmax(1)).detach().numpy().ravel())
    # Enumerate all address events. Addresses 0 and 3 show the same item.
    distribution = {}
    for z in product((0, 1), repeat=len(p)):
        key = (z[0] or z[3], z[1] or z[4], z[2], z[5])
        distribution[key] = distribution.get(key, 0.0) + np.prod(np.where(z, p, 1 - p))
    assert sum(distribution.values()) == pytest.approx(1, abs=1e-14)
    loss = tiny(b, a)
    assert exp(-loss[0].item()) == pytest.approx(distribution[(1, 1, 0, 0)], abs=1e-14)
    assert loss[1].item() == pytest.approx(rates[2].item())
    assert torch.autograd.gradcheck(tiny, (b, a))
    first = tiny(b, a, (0, 1, -1, -1))
    assert first[0] > loss[0]
    assert first[0].item() == pytest.approx(-log(p[0] * p[1] * np.prod(1 - p[2:])))


def test_finite_gradients_blank_and_rare():
    b = torch.tensor(
        [[-1400.0, 0.0, -torch.inf], [-600.0, -3.0, 0.0], [-torch.inf, 0.2, -0.2]],
        dtype=torch.double,
        requires_grad=True,
    )
    a = torch.tensor([-1024.0, -890.0, 975.0], dtype=torch.double, requires_grad=True)
    loss = tiny(b, a)
    assert loss[0] > 900 and loss[1].item() == pytest.approx(975.0, rel=0, abs=2e-12)
    loss.sum().backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    assert b.grad[1, 0].item() == pytest.approx(-1.0, abs=1e-11)
    tiny_rate = torch.tensor(
        [-5000.0, -5.0, 2.0, 1000.0], dtype=torch.double, requires_grad=True
    )
    values = sets.log_seen(tiny_rate)
    assert values[0] == -5000.0 and values[3] == 0
    assert values[1].item() == pytest.approx(log(-expm1(-exp(-5))))
    values.sum().backward()
    assert torch.isfinite(tiny_rate.grad).all()
    assert tiny_rate.grad[0] == 1.0


def test_mode_requires_pooling_and_separate_items():
    x = np.zeros((5, 4))
    x[0, 1] = 0.45
    x[2, 1] = 0.47
    x[3, 1] = 0.82
    x[1, 0] = log(2.0)
    mode = sets.choose("ABABC", x)
    assert [t.start for t in mode.pooled] == [2, 3]
    assert mode.pooled[0].places == 2 and mode.pooled[0].mass == pytest.approx(0.92)
    assert mode.single == mode.pooled[:1] and mode.individual == mode.pooled[1:]
    assert mode.pooled[0].chance == pytest.approx(1.0 - exp(-0.92))
    assert mode.nearest_gap == 0 and mode.inspected == (1, 2)
    assert not sets.choose("A", [[log(2.0)]]).pooled
    assert sets.choose("A", [[np.nextafter(log(2.0), np.inf)]]).pooled


def test_complete_set_mode_for_small_pages():
    rng = np.random.default_rng(28)
    for _ in range(80):
        n = 4
        words = tuple(rng.integers(0, 2, n))
        band = np.zeros((n, 3))
        for i in range(n):
            band[i, : min(n - i, 3)] = rng.random(min(n - i, 3))
        distribution = {}
        for i in range(n):
            for k in range(1, 1 + min(3, n - i)):
                item = words[i : i + k]
                distribution[item] = distribution.get(item, 0.0) + band[i, k - 1]

        def mass(mask):
            return np.prod(
                [
                    -expm1(-r) if on else exp(-r)
                    for on, r in zip(mask, distribution.values(), strict=True)
                ]
            )

        choice = sets.choose(words, band)
        truth = max(product((0, 1), repeat=len(distribution)), key=mass)
        assert {words[p.start : p.end] for p in choice.pooled} == {
            k for k, z in zip(distribution, truth, strict=True) if z
        }


def test_user_shapes_and_pruning():
    rng = np.random.default_rng(180)
    words = tuple(bytes([int(a)]) * 1024 for a in rng.integers(0, 32, 256))
    band = np.zeros((256, 96))
    for i in range(256):
        k = min(96, 256 - i)
        band[i, :k] = rng.random(k) ** 4 * 0.0005
    band[0, 40] = 1.1
    short = sets.choose(words, band)
    exhaustive = sets.choose(words, band, exhaustive=True)
    assert short.individual == short.pooled == exhaustive.pooled == exhaustive.single
    assert short.inspected == (41,)
    band[-1, 1] = 0.1
    with pytest.raises(ValueError):
        sets.choose(words, band)
    for value in [np.nan, -1.0, np.inf]:
        with pytest.raises(ValueError):
            sets.choose([1], [[value]])


def test_surface_offsets_and_boundaries():
    assert occurrences("aaa", "aa") == [[0, 2], [1, 3]]
    assert occurrences("a" * 100, "a" * 97) == []
    assert runs(["Hot", "tea", ",", "water"], ["B", "I", "O", "B"]) == (
        "Hot tea , water",
        ["Hot tea", "water"],
    )
    with pytest.raises(ValueError):
        runs(["wrong"], ["I"])
