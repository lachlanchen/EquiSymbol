"""Compare sparse target transport to explicit finite span laws."""

from math import log
import torch
import pytest

from research.line_binding.transport import insert, target_loss, observation
from radial.stream_deictic import Reader
from radial.stream_spot import objective


def test_fields_and_padding():
    ids = torch.tensor([[2, 4, 8, 7, 6, 0], [1, 3, 5, 9, 8, 2]])
    q = torch.tensor([2, 6])
    n = torch.tensor([5, 6])
    take = torch.tensor([[1, 0, 1, 1, 0, 1], [0, 0, 1, 1, 1, 1]]).bool()
    view = insert(ids, q, n, take, torch.full_like(ids, 77))
    assert view.ids[0, :8].tolist() == [77, 2, 4, 77, 8, 77, 7, 6]
    assert view.q.tolist() == [3, 10] and view.lengths.tolist() == [8, 10]
    assert view.lift(torch.tensor([[[2, 3], [-1, -1]], [[0, 4], [5, 5]]])).tolist() == [
        [[4, 6], [-1, -1]],
        [[0, 7], [9, 9]],
    ]
    assert view.lift(None) is None


def test_fixed_maximum_and_independent_fields():
    for length in (80, 81, 96, 256):
        ids = torch.arange(length).expand(2, -1)
        sz = torch.tensor([length, length // 2])
        view = insert(ids, sz, sz, torch.ones_like(ids, dtype=torch.bool), ids + 300)
        assert torch.equal(view.ids.gather(1, view.address), ids)
        assert (view.lengths - sz).tolist() == ([8, 8] if length == 80 else [0, 0])
        assert (view.address.diff(dim=1) >= 1).all()


def test_student_is_normalized_before_gather():
    # Every legal interval equally likely. Three teachable events, six possible responses.
    inf = float("-inf")
    teacher = torch.tensor([[[0.0, 0.0], [inf, 0.0]]], dtype=torch.double, requires_grad=True)
    logits = torch.zeros((1, 3, 3), dtype=torch.double, requires_grad=True)
    student = logits.masked_fill(torch.tril(torch.ones(3, 3), -1).bool(), -torch.inf)
    loss, waste = target_loss(student, teacher, torch.tensor([[0, 2]]))
    assert loss.item() == pytest.approx(4 * log(2)) and waste.item() == pytest.approx(0.5)
    loss.backward()
    assert teacher.grad is None
    expected = (
        torch.tensor([[[-1.0, 1.0, -1.0], [0.0, 1.0, 1.0], [0.0, 0.0, -1.0]]], dtype=torch.double) / 3
    )
    torch.testing.assert_close(logits.grad, expected)


def test_distribution_and_gradient_match_enumeration():
    torch.manual_seed(5397)
    x = (
        torch.randn(2, 5, 5, dtype=torch.double)
        .triu()
        .masked_fill(torch.tril(torch.ones(5, 5), -1).bool(), -torch.inf)
    )
    y = torch.randn(2, 7, 7, dtype=torch.double, requires_grad=True)
    addr = torch.tensor([[0, 1, 3, 5, 6], [1, 2, 3, 4, 5]])
    loss, out = target_loss(y, x, addr)
    ref = torch.zeros_like(y)
    old = (x.flatten(1) / 2).softmax(-1).view_as(x)
    for i in range(2):
        for j in range(5):
            for k in range(j, 5):
                ref[i, addr[i, j], addr[i, k]] = old[i, j, k]
    p = (y.flatten(1) / 2).softmax(-1).view_as(y)
    mask = ref > 0
    dense = 4 * torch.where(mask, ref * (ref.clamp_min(1e-20).log() - p.log()), 0.0).sum((1, 2))
    torch.testing.assert_close(loss, dense)
    torch.testing.assert_close(out, (p * (~mask)).sum((1, 2)))
    torch.testing.assert_close(
        torch.autograd.grad(loss.sum(), y)[0], torch.autograd.grad(dense.sum(), y)[0]
    )


def test_same_draws_finite_training():
    torch.manual_seed(33)
    shape = torch.randn(16, 512)
    ids = torch.randint(0, 16, (8, 32))
    n = torch.arange(25, 33)
    q = n - 5

    def sample(choice):
        return observation(ids, q, n, 0, 16, torch.Generator().manual_seed(56), choice)

    base, a = sample(False)
    view, b = sample(True)
    assert torch.equal(a, b) and a[4] > 0 and torch.equal(base.ids, ids)
    net = Reader()
    oracle = net(shape[ids], q, n)
    p = net(shape[view.ids], view.q, view.lengths)
    span = view.lift(torch.tensor([[[2, 6]]] * 8))
    loss, gap = target_loss(p, oracle, view.address)
    sup = objective(p, span)[0]
    assert torch.isfinite(loss + sup).all() and gap.max() > 0
    (loss + sup).mean().backward()
    assert all(t.grad is not None and t.grad.isfinite().all() for t in net.parameters())
