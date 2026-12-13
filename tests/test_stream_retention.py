import torch
from research.train_stream_retention import guidance, midpoint


def test_full_distribution():
    t = torch.tensor(
        [[[1.0, 2.0], [-torch.inf, -1]], [[2.0, -torch.inf], [-torch.inf, -torch.inf]]],
        requires_grad=True,
    )
    s = torch.tensor(
        [[[2.0, 5.0], [-torch.inf, 1]], [[4.0, -torch.inf], [-torch.inf, -torch.inf]]],
        requires_grad=True,
    )
    u = guidance(s, t)
    p, q = (s.flatten(1) / 2).softmax(1), (t.flatten(1) / 2).softmax(1)
    valid = q > 0
    assert torch.allclose(u.sum(), 4 * (q[valid] * (q[valid] / p[valid]).log()).sum())
    u.sum().backward()
    torch.testing.assert_close(s.grad.flatten(1), 2 * (p - q))
    assert torch.isfinite(s.grad).all() and t.grad is None
    assert torch.equal(guidance(s, s), torch.zeros(2))


def test_unmoved_parent_and_midpoint():
    a, b = torch.nn.Linear(4, 1), torch.nn.Linear(4, 1)
    x = torch.randn(8, 4)
    old = a(x)
    c = midpoint(a, b)
    torch.testing.assert_close(c(x), (old + b(x)) / 2)
    assert torch.equal(old, a(x))
