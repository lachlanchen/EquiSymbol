import torch
import numpy as np
import pytest
from research import train_stream_brush as tr


def test_sampling_is_shared():
    y = np.arange(35) % 4
    groups = {k: np.arange(7) + 7 * i for i, k in enumerate(tr.SOURCES)}
    a = tr.order(groups, y, 24)
    b = tr.order(groups, y, 24)
    assert np.array_equal(a, b)
    assert a.shape == (24, 704)
    k = 0
    for i, m in enumerate(tr.SIZES):
        q = a[:, k : k + m].flatten()
        assert (q // 7 == i).all()
        assert all(len(set(z)) == 7 for z in q[: (len(q) // 7) * 7].reshape(-1, 7))
        k += m
    assert tr.rate(1024) == 0.0024
    assert abs(tr.rate(tr.STEPS) / 0.0024 - 0.04) < 1e-12


def test_join_masks():
    x = torch.ones(12, 4, 48, 48)
    y = tr.contrast(x)
    assert y.shape == (12, 48, 48)
    assert (y[::3].sum((1, 2)) == 1152).all()
    assert (y[1::3].sum((1, 2)) == 1152).all()
    assert (y[2::3].sum((1, 2)) == 2304).all()
    with pytest.raises(ValueError):
        tr.contrast(x[:, 1:])


def test_train_objectives():
    torch.manual_seed(15)
    x = torch.rand(12, 1, 48, 48)
    y = torch.arange(10)
    labels = torch.arange(12)
    data = tr.jitter(x, tr.mesh("cpu"))
    assert data.shape == x.shape and 0 <= data.min() <= data.max() <= 1
    net = tr.Brush(11)
    z, v = net.features(data)
    cls = torch.stack([torch.nn.functional.cross_entropy(net.logits(z[:10], d), y) for d in tr.WIDTHS])
    aux = torch.nn.functional.cross_entropy(v, labels)
    for name in tr.METHODS:
        net.zero_grad()
        loss, summary = tr.objective(net, data, y, labels, name)
        assert torch.allclose(loss, (cls.mean() if name == "nested" else cls[-1]) + 0.25 * aux)
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        assert not summary.requires_grad
