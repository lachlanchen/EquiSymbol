import torch
import math
from research.reading_transfer.interaction import losses


def test_pair_mass_with_different_question_widths():
    x = torch.full((3, 6 * 96), -torch.inf, dtype=torch.float64)
    sizes = torch.tensor([[1, 4], [2, 4], [2, 4]])
    addresses = torch.tensor([[0, 96], [192, -1], [0, -1]])
    for i, p in enumerate([[2, 3, 4, 1], [3, 1, 5, 1], [6, 1, 2, 1]]):
        x[i, torch.arange(4) * 96 + sizes[i, 0] * 96] = torch.tensor(p, dtype=x.dtype).log()
    x.requires_grad_()
    a, b, d = losses(x, sizes, addresses, 1)
    assert torch.allclose(a, torch.tensor([2, 2, 10 / 6], dtype=x.dtype).log())
    assert math.isclose(d.item(), math.log(25 / 16))
    assert math.isclose(b.item(), math.log(1 + 16 / 25))
    assert torch.autograd.gradcheck(
        lambda t: losses(x + t, sizes, addresses, 1)[1],
        (torch.zeros(1, 6 * 96, dtype=x.dtype, requires_grad=True),),
        fast_mode=True,
    )


def test_exact_marginal_invariance_for_single_occurrence():
    x = torch.randn(4, 960, dtype=torch.float64)
    sizes = torch.tensor([[1, 8], [2, 8], [3, 7], [2, 8]])
    y = torch.tensor([[0], [96], [5], [0]])
    _, b, d = losses(x, sizes, y, 1)
    delta = torch.tensor([3.0, 8.0, 5.0, 2.0])[:, None].double().expand_as(x).clone()
    delta[0, 96:288] += 7
    delta[1, 192:384] += 7
    delta[0, 96] -= 4
    delta[1, 192] -= 4
    _, e, f = losses(x + delta, sizes, y, 1)
    assert torch.allclose(b, e) and torch.allclose(d, f)
    assert not losses(x, sizes, y, 0)[1].numel()
