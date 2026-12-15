import torch
from research.train_ilm_pointer import compare, score_pair, TEMP


def test_masked_page_kl_and_its_gradient_have_exact_conditioning():
    x = torch.tensor(
        [[[1.0, 3.0, 9.0], [3.0, 2.0, 9.0]], [[8.0, 9.0, 3.0], [6.0, 5.0, 4.0]]],
        requires_grad=True,
        dtype=torch.double,
    )
    y = -x.detach().clone().requires_grad_()
    active = torch.tensor([[True, False], [True, True]])
    allowed = torch.tensor([[True, True, False], [False, False, False]])
    loss, tally = compare(x, y, active, allowed)
    assert tally[0] == 1 and tally[1] == 0 and tally[3] == 2 and tally[4] == 1
    p = torch.softmax(x[0, 0, :2] / TEMP, dim=0)
    q = torch.softmax(y[0, 0, :2] / TEMP, dim=0)
    expect = (q * (q.log() - p.log())).sum()
    assert torch.allclose(loss, expect)
    gradient, teacher = torch.autograd.grad(loss, [x, y], allow_unused=True)
    assert teacher is None
    assert torch.count_nonzero(gradient) == 2
    assert torch.allclose(gradient[0, 0, :2], (p - q) / TEMP)
    zero, stats = compare(x, y, ~active & False, allowed)
    assert zero == 0 and not stats.any()


def test_matched_factor_kl_decreases_without_moving_the_control():
    gen = torch.Generator().manual_seed(1234)
    h, k, a, b, old, y = [
        torch.randn(*s, generator=gen)
        for s in [(4, 3, 7), (4, 5, 6), (4, 7), (4, 6), (4, 3, 5), (4, 3, 5)]
    ]
    allowed = torch.rand(4, 5, generator=gen) > 0.2
    mask = torch.rand(4, 3, generator=gen) > 0.4
    base = old.clone()
    a.requires_grad_()
    b.requires_grad_()
    f, stats = score_pair(h, k, allowed, mask, a, b, old, y)
    assert f > 0 and stats[0] > 0
    da, db = torch.autograd.grad(f, (a, b))
    g, _ = score_pair(h, k, allowed, mask, a - da, b - db, old, y)
    assert g < f and torch.equal(base, old)
