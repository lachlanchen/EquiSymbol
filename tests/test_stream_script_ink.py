"""Optical inputs and shared symbol projections. No release or training data."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from radial.stream_script_ink import Ink, images, trust, SENSOR, ARMS
from research import train_stream_script_ink as fit


def test_planes():
    v = torch.zeros((2, SENSOR), dtype=torch.uint8)
    v[1, 17] = 238
    v[0, 256 + 49] = 121
    x = images(v)
    assert x.shape == (2, 2, 48, 48)
    assert torch.allclose(x[0, 0, 1, 1], torch.tensor(121 / 255))
    assert (x[1, 1, 3:6, 3:6] == 238 / 255).all()
    assert x.count_nonzero() == 10
    with pytest.raises(ValueError):
        images(v.float())
    with pytest.raises(ValueError):
        images(v[:, 1:])


def test_pairing():
    a, b = (fit.setup(v) for v in ARMS)
    assert a[1] == b[1]
    assert a[0].sizes()["total"] > 2 * b[0].sizes()["total"]
    assert b[0].sizes()["rows"] == 772 and a[0].sizes()["rows"] == 34840
    assert torch.unique(b[0].word, dim=0).shape == (34840, 4)
    assert fit.rate(1) < fit.rate(1024) > fit.rate(fit.STEP) > 0


def test_projection_and_gradient():
    torch.manual_seed(5)
    original = Ink("field", 217)
    z = torch.randn(11, 160)
    weight = original.table
    manual = F.normalize(sum(F.embedding(c, weight) for c in original.word.T))
    dense = F.linear(z, manual)
    projected = F.linear(z, original.directions())
    torch.testing.assert_close(dense, projected)
    torch.testing.assert_close(
        torch.autograd.grad(dense.sum(), weight)[0],
        torch.autograd.grad(projected.sum(), weight)[0],
        atol=0.0002,
        rtol=0.0002,
    )
    assert torch.isfinite(projected).all()
    assert (projected.softmax(-1).sum(1) - 1).abs().max() < 1e-6


@pytest.mark.parametrize("arm", ARMS)
def test_observation(arm):
    torch.manual_seed(11)
    net = Ink(arm, 220)
    x = torch.randint(256, (5, SENSOR), dtype=torch.uint8)
    with pytest.raises(ValueError):
        net.predict(x)
    branches = net(images(x))
    (branches[0].sum() + branches[1].sum()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    net.eval()
    with torch.inference_mode():
        i, p, s = net.predict(x, directions=net.directions())
        c, t = net(images(x))
        assert i.tolist() == c.argmax(1).tolist()
        torch.testing.assert_close(c.softmax(1).max(1).values, p)
        torch.testing.assert_close(t.softmax(1), s)
        assert i[0] == net.predict(x[:1])[0][0]


def test_reserve():
    bank = np.array([0] * 4 + [1] * 8 + [2] * 18)
    labels = np.arange(len(bank)) % 8
    z = fit.plan.reserve(labels, bank, 25, 16)
    assert np.array_equal(z, fit.plan.reserve(labels, bank, 25, 16))
    assert (np.bincount(z.flatten()) > 0).all()
    assert np.array_equal(bank[z], np.tile([0] * 4 + [1] * 4 + [2] * 8, (25, 1)))
    assert trust(
        torch.tensor([0.50, 0.49, 0.7]),
        torch.tensor([[0.05, 0.50, 0.45], [0.0, 1.0, 0.0], [0.06, 0.94, 0.0]]),
    ).tolist() == [True, False, False]
