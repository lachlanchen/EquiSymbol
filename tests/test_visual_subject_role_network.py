import itertools
import math
import torch
import pytest
from equisymbol.visual_dialogue import subject_role as r
from equisymbol.visual_dialogue import fovea as f


def test_global_validity():
    torch.manual_seed(11)
    block = r.Context()
    x = torch.randn(3, 61, r.WIDTH, requires_grad=True)
    valid = torch.ones((3, 61), dtype=torch.bool)
    valid[1, 11:] = False
    y = block(x, valid)
    other = x.detach().clone()
    other[1, 12:] += torch.randn_like(other[1, 12:])
    assert torch.equal(y[valid], block(other, valid)[valid])
    y[0, 0].mean().backward()
    assert x.grad[0, -1].norm() > 0 and x.grad[1].norm() == 0


def test_geometry_and_objective():
    torch.manual_seed(444)
    xy = torch.tensor([[160, 96], [120, 112], [168, 112], [170, 111]])
    target = torch.tensor([[65.0, 55.0], [62.0, 57.0], [96.0, 18.0], [80.0, 34.0]])
    x = torch.rand(4, 1, 64, 96)
    for key in ("local", "global", "group"):
        net = r.network(key)
        logits, locations = net(x, xy)
        assert locations.shape == (4, 16 * 24, 2)
        assert torch.isfinite(logits[0]).sum() == 20 * 12 + 1
        j, a, b, d = r.objective(key, logits, locations, target, 24)
        assert b >= a
        if key != "group":
            original, *_ = f.loss(logits, locations, target, 24)
            torch.testing.assert_close(j, original)
        j.backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in net.parameters()
        )
    with pytest.raises(ValueError):
        r.network("guess")


def test_likelihood_charge_and_gradient():
    p = torch.tensor(
        [0.5, 1.0, 1.0, 1.0, 0.125, 0.666, 0.65, 0.521], dtype=torch.float64
    )
    losses = (-p.log()).requires_grad_(True)
    j = r.cover(losses)
    assert abs(j[0].item() - math.log(1.25)) < 1.0e-14
    j.sum().backward()
    torch.testing.assert_close(losses.grad, losses.reshape(2, 4).softmax(-1).flatten())
    assert torch.all(4 * j.expm1() + 1.0e-14 >= (p <= 0.5).reshape(2, 4).sum(-1))
    with pytest.raises(ValueError):
        r.cover(losses[:6])


def test_every_margin():
    for first, swap, second, last in itertools.product(range(-3, 4), repeat=4):
        a = (first + swap + second + last) / 4
        b = (first + swap - second - last) / 4
        c = (first - swap + second - last) / 4
        e = (first - swap - second + last) / 4
        charge = max(abs(a + c) - e, abs(a - c) + e)
        assert charge >= abs(e)
        assert b - charge == min(first, swap, -second, -last)
        assert (b > charge) == (first > 0 and swap > 0 and second < 0 and last < 0)
