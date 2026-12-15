"""Exact optical modes and a bounded-memory replacement for dense CE."""

import torch
import torch.nn.functional as F

from radial.glyph_law import Dense, Shared, TOTAL, WIDTH, DIRECT, FAN


def bank(n):
    return torch.arange(n * 256, dtype=torch.long).view(n, 256).to(torch.uint8)


def test_head_sizes_and_prior():
    pictures = torch.zeros(1, 256, dtype=torch.uint8).expand(TOTAL, -1)
    a = Shared(pictures)
    b = Dense(pictures)
    assert sum(p.numel() for p in a.parameters()) == 193440
    assert sum(p.numel() for p in b.parameters()) == 9658624
    assert a.groups == 147 and int(a.valid[-1].sum()) == 97
    assert "bank" not in a.state_dict() and "bank" not in b.state_dict()
    for p in a.parameters():
        p.data.zero_()
    h = torch.ones(1, WIDTH)
    mass = a.log_distribution(h).exp()
    torch.testing.assert_close(mass, torch.full_like(mass, 1 / TOTAL), atol=1e-10, rtol=1e-6)
    assert a.choose(h).item() == 0


def test_pruned_mode_and_training():
    for seed in range(5):
        torch.manual_seed(472 + seed)
        a = Shared(bank(4 * FAN + seed + 1))
        x = torch.randn(16, WIDTH) * (seed + 1)
        y = torch.randint(0, a.total, (16,))
        y[:5] = torch.tensor([0, DIRECT - 1, DIRECT, DIRECT + FAN - 1, a.total - 1])
        distribution = a.log_distribution(x)
        assert distribution.shape == (16, a.total)
        torch.testing.assert_close(distribution.logsumexp(-1), torch.zeros(16), atol=2e-6, rtol=0)
        assert torch.equal(a.choose(x), distribution.argmax(-1))
        d = F.nll_loss(distribution, y, reduction="sum")
        s = a.study(x, y)
        torch.testing.assert_close(d, s)
        for left, right in zip(
            torch.autograd.grad(d, tuple(a.parameters())), torch.autograd.grad(s, tuple(a.parameters()))
        ):
            torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)


def test_incomplete_and_cross_group_ties():
    a = Shared(bank(3 * FAN + 1))
    for w in a.parameters():
        w.data.zero_()
    # A large group is the most probable root. Its best leaf loses.
    h = torch.zeros(2, WIDTH)
    h[0, 0] = h[1, 1] = 1
    a.root.weight.data[DIRECT, 0] = 0.1
    a.root.weight.data[-1, 0] = 1.0
    a.root.weight.data[DIRECT : DIRECT + 2, 1] = 2.0
    expected = torch.tensor([3 * FAN, DIRECT])
    assert torch.equal(a.log_distribution(h).argmax(-1), expected)
    assert torch.equal(a.choose(h), expected)
    assert torch.equal(a(h[:, None, :])[:, 0], a.bank[expected].float() / 255)
    # Empty draw subset and no tail observations are both legitimate.
    assert a.study(h[:0], expected[:0]).item() == 0
    assert torch.isfinite(a.study(h, torch.tensor([0, 0])))


def test_chunked_sum_and_vjp():
    torch.manual_seed(8718)
    for n in (0, 1, 13):
        a = Dense(bank(523)).double()
        x = torch.randn(n, WIDTH, dtype=torch.float64, requires_grad=True)
        y = torch.randint(0, a.total, (n,))
        spec = -0.125 * F.cross_entropy(a.rows(x), y, reduction="sum")
        fast = -0.125 * a.study(x, y, chunk=4)
        torch.testing.assert_close(fast, spec, atol=2e-13, rtol=1e-12)
        for left, right in zip(
            torch.autograd.grad(spec, (x, a.rows.weight)), torch.autograd.grad(fast, (x, a.rows.weight))
        ):
            torch.testing.assert_close(left, right, atol=5e-14, rtol=1e-12)
