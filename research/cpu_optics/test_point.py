"""Parity of the conditional value elimination and its evidence and tie rules."""

import torch
import pytest
from equisymbol.point_page import reduce_keys
from equisymbol.open_page import _measure
from equisymbol.alphabet_attention import sequential


@pytest.mark.parametrize("n,block", [(1, 1), (3, 2), (19, 7), (2051, 1024)])
def test_dropout(n, block):
    g = torch.Generator().manual_seed(6126 + n)

    def mk(m):
        return torch.nn.functional.normalize(torch.randn(m, 256, generator=g))

    x, y = mk(14), mk(n)
    if n > block:
        x[1] = y[0]
        y[-1] = y[0]
    large = torch.randn((n, 128), generator=g)
    slots = torch.arange(n)
    mask = torch.arange(len(x)) % 5 == 0
    scale = torch.tensor(96.0)
    a, b = _measure(x, y, large, scale, slots, mask, 0.5, block=block)
    summary, norm = reduce_keys(x, y, scale, slots, mask, 0.5, block)
    assert torch.equal(a, summary) and torch.equal(norm, b.norm)
    value, choice, _ = sequential(
        x,
        y,
        large,
        scale,
        slots,
        mask,
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.bool),
        0.5,
        block=block,
    )
    assert torch.equal(value[:3], a) and torch.equal(choice, summary[0].long())
    # The first of identical entries wins across slabs.
    if n > block:
        assert int(choice[1]) == 0
    assert summary[2, 0].item() == 1 and summary[1, 0].item() == 0


def test_boundary():
    a, xy = reduce_keys(
        torch.ones(1, 1),
        torch.ones(2, 1),
        torch.tensor(96.0),
        torch.tensor([12, 2]),
        torch.tensor([False]),
        0.5,
        1,
    )
    assert a.tolist() == [[0.0], [12.0], [0.5]] and xy.tolist() == [[96.0], [2.0]]
