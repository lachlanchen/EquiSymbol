"""Independent enumeration of all intervals, including cross-window candidates."""

import pytest
import torch
from research.quote_ends.loss import edge_cost


@pytest.mark.parametrize("width", [1, 2, 4, 7, 96])
def test_all_addresses_and_derivatives(width):
    # A nine-mark page split after three and six, and a three-mark page.
    # Windows have additional context either side and appear out of storage order.
    mem = torch.tensor([[2, 0, 3], [1, -1, -1]])
    prompt = torch.tensor([2, 1, 2, 2])
    bounds = torch.tensor([[2, 5], [0, 3], [0, 3], [1, 4]])
    positive = torch.full((4, 3), -1)
    torch.manual_seed(9345)
    view = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    log = torch.randn(4, 14 * width, dtype=torch.float64, requires_grad=True)
    expected = []
    for page, n in enumerate((9, 3)):
        # repeated occurrence, different owners; a shared last glyph can be
        # reached from an earlier owner. The second page has two occurrences.
        targets = (
            [(3, 3 + min(2, width)), (6, 6 + min(2, width))]
            if page == 0
            else [(0, 1), (2, 3)]
        )
        scores = [[], [], []]
        for a in range(n):
            slot = a // 3
            win = int(mem[page, slot])
            pos = a % 3 + int(bounds[win, 0]) + int(prompt[win])
            for end in range(a + 1, min(a + width, n) + 1):
                addr = pos * width + end - a - 1
                term = log[win, addr] + view[page, slot]
                if (a, end) in targets:
                    positive[win, (positive[win] >= 0).sum()] = addr
                    scores[0].append(term)
                if a in {i for i, _ in targets}:
                    scores[1].append(term)
                if end in {j for _, j in targets}:
                    scores[2].append(term)
        z, left, right = [torch.stack(x).logsumexp(0) for x in scores]
        expected.append(0.5 * (left + right) - z)
    expected = torch.stack(expected)
    real = edge_cost(view, log, mem, prompt, bounds, positive, width)
    torch.testing.assert_close(real, expected, atol=1e-12, rtol=1e-12)
    assert (real >= -1e-12).all()
    shifted = edge_cost(view + 8, log - 5, mem, prompt, bounds, positive, width)
    torch.testing.assert_close(real, shifted)
    for x, y in zip(
        torch.autograd.grad(real.sum(), (log, view)),
        torch.autograd.grad(expected.sum(), (log, view)),
        strict=True,
    ):
        torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)


def test_lengthening_toward_previous_owner():
    # Answer [1,2) has weight 1. Candidate [0,2) has weight 3.
    # It is the only rival with either end fixed.
    v = torch.tensor([[0.0, 0.0]])
    q = torch.zeros((2, 4))
    q[0, 1] = torch.log(torch.tensor(3.0))
    out = edge_cost(
        v,
        q,
        torch.tensor([[0, 1]]),
        torch.tensor([0, 0]),
        torch.tensor([[0, 1], [0, 1]]),
        torch.tensor([[-1], [0]]),
        2,
    )
    torch.testing.assert_close(out, torch.log(torch.tensor([2.0])))


def test_other_region_cannot_help():
    # A wrong region with no shared endpoint is invisible to this loss.
    log = torch.tensor([[0.0, -torch.inf, -100.0, -torch.inf]])
    out = edge_cost(
        torch.zeros((1, 1)),
        log,
        torch.tensor([[0]]),
        torch.tensor([0]),
        torch.tensor([[0, 2]]),
        torch.tensor([[2]]),
        2,
    )
    assert out.item() == 0
