"""The partner geometry contributes no trainable weights or gradients to the teacher."""

import math
import pytest
import torch
from torch.nn import functional as F
from research import train_stream_oracle as trial
from research.stream_oracle_fit import TAGS


def test_distances_mask_and_independent_reference():
    rng = torch.Generator().manual_seed(3288)
    z = F.normalize(torch.randn(7, 6, generator=rng), dim=1).requires_grad_()
    v = torch.randn(7, 11, generator=rng, requires_grad=True)
    labels = torch.tensor([1, 1, 2, 3, 3, 4, 1])
    delta = trial.distances(z, v, labels)

    def row(a, i):
        values = []
        for j in range(len(a)):
            if labels[i] != labels[j]:
                values.append(float(F.cosine_similarity(a[i], a[j], dim=0)))
        norm = math.sqrt(sum(x * x for x in values))
        return [x / norm for x in values]

    expected = (
        sum(sum((x - y) ** 2 for x, y in zip(row(z.detach(), i), row(v.detach(), i))) for i in range(7))
        / 14
    )
    assert abs(float(delta.detach()) - expected) < 1e-6
    delta.backward()
    assert v.grad is None and z.grad.norm() > 1e-5
    assert trial.distances(z.detach(), v, labels * 0) == 0


def test_geometry_unchanged_by_independent_rotations_and_order():
    rng = torch.Generator().manual_seed(1044)
    z = F.normalize(torch.randn(11, 5, generator=rng), dim=1)
    v = z[:, [4, 2, 3, 0, 1]] * torch.tensor([1, -1, -1, 1, 1.0])
    y = torch.arange(len(z))
    assert trial.distances(z, v, y) < 1e-12
    assert trial.distances(z, v.roll(1, dims=0), y) > 0.1
    order = torch.randperm(len(z), generator=rng)
    assert trial.distances(z[order], v[order], y[order]) < 1e-12


def test_same_native_gradients_at_zero_guidance(monkeypatch):
    torch.manual_seed(132)
    monkeypatch.setattr(trial, "S", 8)
    monkeypatch.setattr(trial.base, "PAIRS", 4)
    module = trial.base.Training(17).eval()
    x = torch.rand(10, 1, 48, 48)
    v = torch.randn(8, 41)
    y = torch.tensor([0, 3, 5, 9, 0, 3, 5, 9, 1, -100])
    k = torch.tensor([1, 2, 3, -100, 1, 2, 3, 0, 7, 8])
    with torch.autocast("cpu", enabled=False):
        actual, summary = trial.supervised(module, x, y, k, v, trial.base.N)
        z, p = module.eye(x)
        sim, logits = trial.base.margin_scores(z, module.table, y)
        expected = F.cross_entropy(logits, y) + 0.35 * F.cross_entropy(p, k)
    assert actual.item() == expected.item()
    assert summary[2] > 0

    def grads(loss):
        return torch.autograd.grad(loss, tuple(module.parameters()))

    a, b = grads(actual), grads(expected)
    assert all(torch.equal(u, w) for u, w in zip(a, b))
    assert trial.coefficient(trial.base.N) == 0 and trial.coefficient(1) > 0.9999
    earlier, _ = trial.supervised(module, x, y, k, v, 1)
    assert earlier.item() > expected.item()


def test_seed_and_fail_closed():
    assert [trial.arm(t) for t in TAGS] == [
        (843006, False),
        (843006, True),
        (843007, False),
        (843007, True),
    ]
    with pytest.raises(ValueError):
        trial.run(None, TAGS[0], trial.work.DESIGN)
    with pytest.raises(ValueError):
        trial.run(None, TAGS[1], trial.work.DESIGN)
    with pytest.raises(ValueError):
        trial.run(None, TAGS[2], trial.work.DESIGN, "new")
    with pytest.raises(ValueError):
        trial.matched({})
