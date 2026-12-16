"""Exhaust every residual group and compare to full pixel-valued supervision."""

import pytest
import torch
from radial.glyph_law import Shared, DIRECT, FAN, WIDTH, TOTAL
from equisymbol.partition import PartitionTutor, _plan, _sample


def heads(n, rows=6):
    torch.manual_seed(8126003)
    bank = torch.randint(256, (n, 256), dtype=torch.uint8)
    return (
        Shared(bank.clone()),
        Shared(bank),
        *[torch.randn(rows, WIDTH, requires_grad=True) for _ in range(2)],
    )


def test_full_distribution_gradients_and_variance():
    student, teacher, h, t = heads(DIRECT + 2 * FAN + 3)
    target = torch.tensor([0, 255, 256, 611, 769, 770])
    transfer = PartitionTutor(student, teacher)
    plan = _plan(teacher.root(t) + teacher.bias, target, DIRECT, FAN)
    assert plan.anchor.tolist()[2:] == [0, 1, 2, 2]
    residual = plan.others.softmax(-1)
    mean = second = 0
    for other in range(teacher.groups):
        terms = transfer._score(h, t, plan, torch.full_like(target, other))
        torch.testing.assert_close(terms.supervised.sum(), student.study(h, target))
        mean = mean + terms.transferred * residual[:, other]
        second = second + terms.transferred.square() * residual[:, other]
    full = -student.log_distribution(h)
    q = teacher.log_distribution(t).detach().exp()
    exact = (q * full).sum(-1)
    torch.testing.assert_close(mean, exact, rtol=2e-6, atol=2e-6)
    assert torch.all((second - mean**2) < (q * (full - exact[:, None]).square()).sum(-1))
    params = [h, *student.parameters(), t, *teacher.parameters()]
    actual = torch.autograd.grad(mean.sum(), params, allow_unused=True)
    expected = torch.autograd.grad(exact.sum(), [h, *student.parameters()])
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=4e-7)
    assert all(a is None for a in actual[len(expected) :])


def test_one_group_and_empty_rows():
    for size in (0, 6):
        student, teacher, h, t = heads(DIRECT + 1, size)
        target = torch.arange(size) % 2 * DIRECT
        terms = PartitionTutor(student, teacher)(
            h, t, target, generator=torch.Generator().manual_seed(1)
        )
        exact = -(teacher.log_distribution(t).detach().exp() * student.log_distribution(h)).sum(-1)
        torch.testing.assert_close(terms.transferred, exact)
        (terms.supervised + terms.transferred).sum().backward()
        assert t.grad is None and torch.isfinite(h.grad).all()


def test_residual_mass_is_not_one_minus_pivot():
    z = torch.tensor([[0.0, -1.0, -2.0, -3.0], [0.0, -19.0, -38.0, -79.0], [55.0, 3.0, 3.0, 3.0]])
    d = _plan(z, torch.tensor([2, 1, 0]), 1, 1)
    assert d.anchor.tolist() == [1, 0, 0]
    assert float(d.remainder[0]) < 0.35
    assert float(d.remainder[1]) > 0 and z.softmax(-1)[1, 0] == 1
    assert float(d.remainder[2]) > 0
    assert torch.isneginf(d.others.gather(1, d.anchor[:, None])).all()


def test_sampling_frequencies_and_replay():
    z = torch.tensor([[2.0, -1.0, -torch.inf, 0.8]]).expand(60000, -1)
    gen = torch.Generator()
    got = _sample(z, gen.manual_seed(37))
    again = _sample(z, gen.manual_seed(37))
    assert torch.equal(got, again) and not (got == 2).any()
    torch.testing.assert_close(got.bincount().float() / len(got), z[0].softmax(0), rtol=0, atol=0.005)


def test_reject_different_banks_and_bad_rows():
    a, b, h, t = heads(DIRECT + 1)
    with pytest.raises(ValueError):
        PartitionTutor(a, a)
    transfer = PartitionTutor(a, b)
    with pytest.raises(ValueError):
        transfer(h, t, torch.zeros(len(h)), generator=torch.Generator())
    with pytest.raises(RuntimeError):
        transfer(h, t, torch.full((len(h),), DIRECT + 1), generator=torch.Generator())
    b.bank[0, 0] ^= 1
    with pytest.raises(ValueError):
        PartitionTutor(a, b)
    b.bank[0, 0] ^= 1
    b.valid[0, 1] = True
    a.valid[0, 1] = True
    with pytest.raises(ValueError):
        PartitionTutor(a, b)


def test_real_partition_short_final_group():
    a, b, h, t = heads(TOTAL)
    x = torch.tensor([9, 0, DIRECT, TOTAL - 97, TOTAL - 1, 2661])
    terms = PartitionTutor(a, b)(h, t, x, generator=torch.Generator().manual_seed(78))
    torch.testing.assert_close(terms.supervised.sum(), a.study(h, x))
    assert torch.isfinite(terms.transferred).all()
    terms.transferred.sum().backward()
    assert t.grad is None and all(torch.isfinite(p.grad).all() for p in a.parameters())


def test_uniform_over_pictures_can_favor_single_symbol_for_loss_variance():
    # Same probability for every picture despite a short last group.
    # Root and local surprises cancel for a sampled joint symbol.
    a, b, h, t = heads(TOTAL, 1)
    with torch.no_grad():
        for net in (a, b):
            for p in net.parameters():
                p.zero_()
    tr = PartitionTutor(a, b)
    plan = _plan(b.root(t) + b.bias, torch.tensor([DIRECT]), DIRECT, FAN)
    by_group = torch.arange(a.groups)
    expand = type(plan)(*(v.expand(a.groups, *v.shape[1:]) for v in plan))
    scores = tr._score(h.expand(a.groups, -1), t.expand(a.groups, -1), expand, by_group)
    full = -a.log_distribution(h)
    assert (full.max() - full.min()).item() < 2e-6
    mass = plan.others.softmax(-1)[0]
    x = scores.transferred
    v = mass @ ((x - mass @ x) ** 2)
    assert v > 0.001 and full.var() < 1e-10
    # A known conditional offset removes that size effect in the value.
    # Leave the pre-registered transfer objective unchanged.
    adjusted = x - plan.remainder * (a.log_size - mass @ a.log_size)
    torch.testing.assert_close(mass @ adjusted, mass @ x)
    assert (mass @ ((adjusted - mass @ adjusted) ** 2)).item() < 1e-10
