"""The strict C11 path must produce identical floating-point bits."""

import torch
import pytest
from radial.stream_brush import Brush, walsh
from radial.stream_packed_brush import PackedBrush, PackedGrid
from radial.stream_brush_field import Deferred
from radial.stream_shared_brush import SharedBrush, SharedGrid
from radial.stream_fast_field import FastField, transform, add, compiled


def same(a, b):
    assert a.dtype == b.dtype == torch.float64 and a.shape == b.shape
    assert a.numpy().tobytes() == b.numpy().tobytes()


def test_strides():
    assert compiled()[1]["binary_bytes"] > 0
    for m in (1, 4, 64, 256, 1024, 65536):
        u = torch.randn(m, 9, dtype=torch.float64).t()
        u[0, :] = -0.0
        snap = u.clone()
        same(walsh(u), transform(u))
        same(snap, u)
        torch.testing.assert_close(transform(transform(u)), u, atol=1e-13, rtol=0)
    u = torch.zeros(1, 3, dtype=torch.float64)
    for bad in (u, u.float(), u[0], u[:, :2].neg().fill_(float("nan")), u[0:0]):
        with pytest.raises(ValueError):
            transform(bad)
    with pytest.raises(ValueError):
        add(u, torch.ones(1, 1, dtype=torch.uint8))
    with pytest.raises(ValueError):
        add(torch.ones(2, 255, 1, dtype=torch.float64), torch.ones(1, 2, dtype=torch.uint8))


@pytest.mark.parametrize("kind", [0, 1, 2])
def test_retrieval(kind):
    torch.manual_seed(717)
    body = Brush(273)
    if kind == 0:
        layer = Deferred(body.eval().requires_grad_(False))
    else:
        C, G = (PackedBrush, PackedGrid) if kind == 1 else (SharedBrush, SharedGrid)
        net = (
            C(
                body,
                torch.randint(0, 256, (273, 32 if kind == 1 else 48), dtype=torch.uint8),
                torch.randn(32 if kind == 1 else 6, 256, 8),
            )
            .eval()
            .requires_grad_(False)
        )
        layer = G(net)
    fast = FastField(layer)
    for k in (1, 7, 96, 128):
        z = torch.randn(k, 128)
        z[0].zero_()
        if kind:
            same(layer.linear(z), fast.linear(z))
        for edit in (None, lambda w: w + layer.code(7) * 77.0):
            x, y = layer.scores(z, edit)
            a, b = fast.scores(z, edit)
            same(x, a)
            same(y, b)
    with pytest.raises(ValueError):
        fast.scores(z, lambda w: w.float())
