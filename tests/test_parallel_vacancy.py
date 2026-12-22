import math
import torch
from torch.nn import functional as F
from equisymbol import parallel_vacancy as m
from equisymbol.phrase_reader import Field


def test_equal_visible_weight():
    # A selected interval can occupy part of a run in each direction.
    f = Field(
        torch.zeros(2, 5, dtype=torch.long),
        torch.tensor([[1, 1, 2, 2, 2, 3, 3, 0], [1, 1, 1, 2, 2, 0, 0, 0]]),
        torch.randn(2, 8, 384),
        torch.zeros(2, 8, 18),
        torch.tensor([[2, 5], [3, 2]]),
    )
    g = m.legacy.cuts.bands(f)
    readings = [torch.randn(2, 5, 1024) for _ in range(3)]
    best = torch.tensor([3 * m.W + 2, 3 * m.W + 1])
    masks = m.filters(f, best)
    torch.testing.assert_close(
        masks.sum(-1), torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    )
    x = m.describe(
        f, best, g, readings, torch.tensor([[-34.0, -2, 3, 4, 5, 42], [1.0] * 6])
    )
    assert x.size() == (2, m.WIDTH)
    assert x[0, -6] == -4 and x[0, -1] == 4
    for i, r in enumerate(readings):
        img = x[:, : m.N].reshape(2, 3, 4, 1024)[:, i]
        # Rounding ties can be approached from different sides in two sums.
        y = (r[0, 2] * 2 + r[0, 3]) / 3
        torch.testing.assert_close(img[0, 2], y, rtol=0.004, atol=1.0e-6)
        assert img[1, -1].abs().max() == 0
    layer = m.Evidence()
    assert layer(x).shape == (2, 2)


def test_loss_reproduces_three_categories():
    z = torch.tensor(
        [[0.7, -2.0], [1.0, 2.0], [-1.0, 0.0], [-42.0, 44.0]],
        requires_grad=True,
        dtype=torch.float64,
    )
    p = m.event_logs(z)
    torch.testing.assert_close(p.exp().sum(-1), torch.ones(4, dtype=torch.float64))
    torch.testing.assert_close(p[:, 0] - p[:, 2], m.hit_odds(z))
    y = torch.tensor([0, 2, 1, 2])
    w = torch.ones_like(z[:, 0])
    value = m.loss(z, y, w, False)
    base = F.binary_cross_entropy_with_logits(z[:, 0], (y < 2).double())
    ok = F.binary_cross_entropy_with_logits(
        z[[0, 2], 1], torch.tensor([1.0, 0.0], dtype=z.dtype)
    )
    torch.testing.assert_close(value, base + ok / 2)
    assert m.loss(z, y, w, True) > value
    value.backward()
    assert z.grad[1, 1] == 0 and z.grad[3, 1] == 0


def test_conditional_gradient_and_shift():
    t = torch.tensor([[1.0, 4.0, -1.0, -3.0]], requires_grad=True, dtype=torch.float64)
    cost = m.conditional(t)
    y = t + torch.tensor([[5.0, 5.0, -101.0, -101.0]])
    torch.testing.assert_close(cost, m.conditional(y))
    cost.backward()
    assert abs(t.grad[0, 0] + t.grad[0, 1]) < 1.0e-14
    assert abs(t.grad[0, 2] + t.grad[0, 3]) < 1.0e-14
    assert math.isclose(m.conditional(torch.zeros_like(t)).item(), 2 * math.log(2))
