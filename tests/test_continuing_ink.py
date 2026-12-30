"""No source answers or trained state are needed for the address-law checks."""

import pytest
import torch
from equisymbol import continuing_ink as m, window_reader as windows
from equisymbol.reading_on import filter as f
from research.continuing_ink import reference as ref


def test_balanced_equilateral_codes():
    c = m.frame_codes(75)
    assert c.shape == (76, 128)
    assert (c.sum(1) == 0).all()
    assert torch.equal(c @ c.T, 128 * torch.eye(76))


def test_future_not_current():
    z = torch.arange(8).float()[None, :, None]
    a, v = m.future_codes(z, z[..., 0] < 6)
    torch.testing.assert_close(
        a.flatten(), torch.tensor([2.5, 3.5, 4.0, 4.5, 5.0, 0.0, 0.0, 0.0])
    )
    assert v.tolist() == [[True] * 5 + [False] * 3]


def packed(q, n):
    p = windows.windows(n, q)
    width = max(w.end - w.origin for w in p) + q
    ix = torch.arange(width)
    owner = torch.stack([(ix >= w.bounds[0] + q) & (ix < w.bounds[1] + q) for w in p])
    x = torch.stack([10000 * (j + 1) + ix for j, _ in enumerate(p)])
    return m.View(
        x[..., None].float().expand(-1, -1, m.DEPTH),
        (ix[None, :] < q).expand_as(owner),
        owner,
    ), p


@pytest.mark.parametrize("n,q", [(4096, 256), (4011, 97), (960, 54), (18, 4)])
def test_merge_compares_single_and_batch(n, q):
    view, plan = packed(q, n)
    rows = len(plan)
    origins = torch.tensor([w.origin for w in plan])
    back = m.ownership(
        view,
        torch.zeros(rows, dtype=torch.long),
        torch.arange(rows) == 0,
        origins,
        1,
        n + q + 1,
    )
    assert (back == 0).sum() == 1 and int(back[0, q]) == 0
    assert len(set(back.flatten().tolist())) == n + q + 1
    together = m.merge(view.signal, back)[0]
    separate = m.stack(
        [m.View(*(x[i : i + 1] for x in view)) for i in range(rows)], plan, q, n
    )
    assert torch.equal(together, separate)
    for j, w in enumerate(plan):
        i = q + 1 + w.first
        assert int(together[i, 0]) == 10000 * (j + 1) + w.bounds[0] + q


def test_name_can_continue_across_window_seam_but_not_field_gap():
    q, n = 97, 4011
    v, plan = packed(q, n)
    i = q + plan[0].stop
    assert plan[0].stop == plan[1].first
    x = torch.ones((1, n + q + 1), dtype=torch.int64)
    x[0, q] = 0
    x[0, i : i + 2] = torch.tensor([3, 5])
    prev = torch.zeros_like(x, dtype=torch.float64)
    prev[0, i] = 1
    gen = torch.tensor([[0.22, 0.30, 0.48]], dtype=torch.float64)
    winner, after, route, source, total, *_ = f.write(
        prev, x, gen, prev * 0, torch.tensor([0.9]), 6
    )
    assert (winner.item(), route.item(), source.item()) == (5, 2, i + 1)
    assert total.item() == pytest.approx(0.90) and after[0, i + 1].item() == 1
    prev.zero_()
    prev[0, q - 1] = 1
    assert f.write(prev, x, gen, prev * 0, torch.tensor([0.9]), 6)[0].item() == 2


def test_scan_matches_independent_with_duplicate_letters_and_gap():
    torch.manual_seed(29)
    x = torch.tensor([[2, 2, 1, 0, 2, 1, 4], [1, 1, 0, 1, 2, 3, 0]])
    y = torch.tensor([[2, 1, 4, 0], [1, 2, 3, 0]])
    logits = torch.randn(2, 4, 12, dtype=torch.float64, requires_grad=True)
    values = logits.masked_fill(
        torch.cat([torch.zeros(2, 5, dtype=torch.bool), x == 0], 1)[:, None, :],
        -torch.inf,
    ).softmax(-1)
    j = values[..., 5:]
    d = values.gather(2, y[..., None]).squeeze(2)
    a = torch.rand(2, 4, dtype=torch.float64, requires_grad=True)
    s = ref.teacher(d, j, a, x, y, x > 0)
    t = -f.observed(x, y, j, d, a).sum(1)
    assert torch.allclose(s, t, rtol=1e-13, atol=1e-13)
    u = torch.autograd.grad(s.sum(), (logits, a), retain_graph=True)
    v = torch.autograd.grad(t.sum(), (logits, a))
    for p, q in zip(u, v):
        torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-12)
    fresh = ref.step(
        values[:, 0, :5], j[:, 0], torch.zeros_like(x, dtype=d.dtype), x > 0, a[:, 0]
    )
    assert torch.allclose(
        fresh.literal.sum(1) + fresh.address.sum(1), torch.ones(2, dtype=d.dtype)
    )
    assert torch.allclose(
        ref.choose(fresh, x, 5).probability,
        values[:, 0, :5].scatter_add(1, x, j[:, 0]).amax(-1),
    )


def test_causal_and_cached_with_out_of_bank_glyph():
    torch.manual_seed(37)
    w = m.Writer(11, True)
    x = torch.tensor([[1, 2, 3, 0, 11, 2, 4, 5, 6]])
    signal = torch.randn(*x.shape, m.DEPTH)
    y = torch.tensor([[2, 3, 7, 0]])
    mask = torch.ones_like(y, dtype=torch.bool)
    loss, future = w(x, signal, y, mask)
    (loss + 0.1 * future).mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in w.parameters())
    w.eval()
    u = w.generate(x, signal, 12, limit=10)
    v = w.generate(x, signal, 12, limit=10, cache=False)
    torch.testing.assert_close(u, v, atol=2e-6, rtol=1e-5)
    assert torch.allclose(u[..., 7], torch.ones_like(u[..., 7]), atol=1e-6)
    y2 = torch.tensor([[2, 7, 9, 8]])
    torch.testing.assert_close(
        w(x, signal, y, mask)[0][:, :1], w(x, signal, y2, mask)[0][:, :1]
    )
