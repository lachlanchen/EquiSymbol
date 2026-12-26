"""Synthetic verification without reading a model or a benchmark."""

from types import SimpleNamespace
from hashlib import sha256
import pytest
import torch
from safetensors.torch import save

from equisymbol.visual_dialogue import reading_rotation as r
from equisymbol.visual_dialogue import reading_gain as g


def explicit_plane(z):
    a, w = z
    u = a / a.norm()
    t = (w - w.dot(u) * u) / 2**0.5
    k = torch.outer(u, t) - torch.outer(t, u)
    i = torch.eye(len(u), dtype=z.dtype)
    return torch.linalg.solve(i - k, i + k)


def explicit_tile(z):
    x = torch.eye(16, dtype=z.dtype)
    for b, stage in enumerate(z):
        lo = [j for j in range(16) if not j & (1 << b)]
        hi = [j ^ (1 << b) for j in lo]
        rad = 2 * (stage / 2).atan()
        block = torch.zeros_like(x)
        block[lo, lo] = block[hi, hi] = rad.cos()
        block[lo, hi], block[hi, lo] = rad.sin(), -rad.sin()
        x = x @ block
    return x


@pytest.mark.parametrize("arm", r.ARMS)
def test_map_against_independent_construction_and_input_gradients(arm):
    torch.manual_seed(31)
    x = torch.randn(3, 5, 32, dtype=torch.float64, requires_grad=True)
    if arm == "plane":
        z = torch.randn(2, 32, dtype=x.dtype, requires_grad=True)
        maps = r.plane(z)
        dense = explicit_plane(z)
        assert torch.linalg.matrix_rank(dense - torch.eye(32)) == 2
    else:
        z = torch.randn(4, 2, 8, dtype=x.dtype, requires_grad=True)
        maps = r.tile(z)
        dense = torch.block_diag(*(explicit_tile(t) for t in z.unbind(1)))
        assert torch.linalg.matrix_rank(dense - torch.eye(32)) == 32
    assert torch.allclose(
        dense @ dense.T, torch.eye(32, dtype=x.dtype), atol=1e-13, rtol=0
    )
    y = r.change(x, maps)
    ref = x @ dense
    assert torch.allclose(y, ref, atol=1e-13, rtol=0)
    assert torch.allclose(
        torch.pdist(x.flatten(0, 1)), torch.pdist(y.flatten(0, 1)), atol=1e-13, rtol=0
    )
    dz = torch.randn_like(x)
    a = torch.autograd.grad(y, (x, z), dz)
    b = torch.autograd.grad(ref, (x, z), dz)
    for real, est in zip(a, b):
        assert torch.allclose(real, est, atol=2e-13, rtol=0)


class Site(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.ones(g.WIDTH, dtype=torch.bfloat16), requires_grad=False
        )

    def forward(self, x):
        return self.weight * x


def stock():
    layers = [None] * g.START + [
        SimpleNamespace(**{key: Site() for key in g.NAMES}) for _ in range(r.SITES)
    ]
    return SimpleNamespace(language_model=SimpleNamespace(layers=layers))


def apply(net, x):
    for site in g.layers(net).values():
        x = site(x)
    return x


@pytest.mark.parametrize("arm", r.ARMS)
def test_complete_update_and_decoupled_backward(arm, tmp_path):
    torch.manual_seed(78)
    a = r.Rotation(arm)
    b = r.Rotation(arm)
    net = stock()
    owner = g.identity(g.snapshot(net))
    assert a.vectors.numel() == 81920 and torch.equal(a.vectors, b.vectors)
    x = torch.randn(2, 1, r.WIDTH).bfloat16()
    with torch.no_grad(), a.apply_to(net):
        assert torch.equal(x, apply(net, x))
    with torch.no_grad():
        a.vectors.add_(torch.randn_like(a.vectors) * 0.002)
        b.vectors.copy_(a.vectors)
    y = torch.randn_like(x)
    with a.apply_to(net, accumulate=True):
        for row, inc in zip(x, y):
            apply(net, row).backward(inc)
    for row, inc in zip(x, y):
        with b.apply_to(net):
            apply(net, row).backward(inc)
    assert a.vectors.grad.norm() > 0
    torch.testing.assert_close(a.vectors.grad, b.vectors.grad, rtol=2e-5, atol=2e-5)
    with torch.no_grad(), b.apply_to(net):
        expected = apply(net, x)
    assert not torch.equal(x, expected)
    data = save(a.state_dict())
    f = tmp_path / "a"
    f.write_bytes(data)
    d = sha256(data).hexdigest()
    with pytest.raises(ValueError):
        r.read(arm, digest="0" * 64, file=f)
    loaded = r.read(arm, digest=d, file=f)
    with r.install(net, loaded, origin=owner):
        assert torch.equal(apply(net, x), expected)
        with pytest.raises(RuntimeError), b.apply_to(net):
            pass
    with pytest.raises(ValueError), r.install(net, loaded, origin="bad"):
        pass
    with pytest.raises(ZeroDivisionError), b.apply_to(net):
        1 / 0
    assert torch.equal(x, apply(net, x)) and not b.in_use
    assert all(not n._forward_hooks for n in g.layers(net).values())


def test_degenerate_axis_and_nonfinite_angles_rejected():
    with pytest.raises(ValueError):
        r.check("plane", torch.zeros(r.shape("plane")))
    with pytest.raises(ValueError):
        r.check("tile", torch.full(r.shape("tile"), torch.inf))
