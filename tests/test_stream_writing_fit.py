from __future__ import annotations

import copy

import torch
import pytest

from radial.stream_brush import Brush, GROUP
from research.train_stream_brush import objective
from research.train_stream_writing import loss, lr, neighbours, kl, STEPS, END


def test_temperature_and_off_diagonal():
    z = torch.tensor([[1.0, 0], [0.0, 1.0], [0.0, -1.0], [0.5, 0.5]], requires_grad=True)
    mask = torch.eye(len(z), dtype=torch.bool)
    h = neighbours(z, mask)
    assert not h.softmax(-1).diag().any()
    assert float(h.detach()[0, 3]) == pytest.approx(10 / 2**0.5)
    assert abs(float(kl(h, h).detach())) < 1e-6
    d = kl(h, neighbours(z.flip(0), mask))
    d.backward()
    assert d.item() > 0 and z.grad.isfinite().all() and z.grad.abs().sum() > 0


def test_original_nested_loss_and_frozen_targets():
    torch.manual_seed(7)
    net = Brush(21)
    ref = copy.deepcopy(net).eval().requires_grad_(False)
    x = torch.rand(8, 1, 48, 48)
    y = torch.tensor([0, 4, 9, 10, 10, 11])
    k = torch.tensor([1, 4, 1, 8, -100, -100, GROUP, GROUP])
    q = torch.tensor([0, 1, 2, 8, 8, 9], dtype=torch.int32)
    expected, info = objective(copy.deepcopy(net), x, y, k, "nested")
    base, f = loss(copy.deepcopy(net), x, y, k, q)
    assert torch.equal(expected, base)
    torch.testing.assert_close(f[[0, 1, 4]], info)
    targets = torch.randn(11, 13)
    mask = torch.eye(len(y), dtype=torch.bool)
    taught, m = loss(net, x, y, k, q, targets, mask=mask)
    assert m[2] > 0
    torch.testing.assert_close(taught, base + m[2] * 0.35)
    taught.backward()
    assert torch.isfinite(net.names.grad).all()
    distill, r = loss(net, x, y, k, q, ref=ref, unpack=lambda m: m.names)
    torch.testing.assert_close(distill, base + 0.5 * r[2])
    assert not any(p.grad is not None for p in ref.parameters())
    with pytest.raises(ValueError):
        loss(net, x, y, k, q, targets, ref, mask)


@pytest.mark.parametrize("steps,peak,warm", [(STEPS, 0.00075, 512), (END, 0.00025, 256)])
def test_schedule(steps, peak, warm):
    assert lr(warm, steps) == pytest.approx(peak)
    assert lr(1, steps) == pytest.approx(peak / warm)
    assert lr(steps, steps) == pytest.approx(0.04 * peak)
