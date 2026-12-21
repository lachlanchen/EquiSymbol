"""The directional shortcut and comparison arms on variable alphabets."""

import torch
from torch.testing import assert_close
import pytest
from equisymbol.visual_dialogue.gap_reader import GapReader, Shape
from equisymbol.visual_dialogue import idiom_paths as p


@pytest.mark.parametrize(
    "length,overlap", [(4, False), (1, False), (4, True), (3, True)]
)
@torch.inference_mode()
def test_path(length, overlap):
    torch.manual_seed(15)
    n = 15
    net = GapReader(
        Shape(width=32, heads=4, hidden=40, blocks=2, classes=n, steps=11, side=6)
    ).eval()
    table = torch.randn(n, 32)
    x = torch.randint(n, (3, 11))
    x[0, :2] = n
    x[1, -2:] = n
    y = torch.randint(n, (3, 5, length))
    y[:, 0] = 0
    if overlap:
        y[:, -1] = y[:, 1]
    terms = p.read(net, table, x, y)
    literal = p.traverse(net, table, x, y)
    assert_close(terms[:, :, :2], literal, rtol=2e-5, atol=2e-6)
    assert not torch.count_nonzero(terms[:, 0, :2])
    if overlap:
        assert_close(terms[:, -1], terms[:, 1])
    if length == 1:
        assert_close(terms[:, :, 0], terms[:, :, 1])
    sl = p.slot_field(x, y)
    z = x.clone()
    z[:, sl] = 0
    assert_close(p.read(net, table, z, y), terms)
    for a in range(y.size(1)):
        z[:, sl] = y[:, a]
        all_p = net.given(*p.window(table, z)).log_softmax(-1)
        assert_close(
            all_p[:, sl].gather(-1, y[:, a, :, None]).squeeze(-1).double(),
            terms[:, a, 2],
            rtol=1e-5,
            atol=1e-6,
        )


def test_matched_exchange():
    terms = torch.randn(8, 10, 4, 4, dtype=torch.float64)
    iso = torch.randn(1, 10, 4, 4, dtype=torch.float64)
    scores = p.policies(terms, iso)
    bridge, paths, left, right, full, opened, centred, gap, isolated, exchange = (
        scores.unbind(-1)
    )
    assert_close((left + right) / 2, bridge)
    assert_close(paths - isolated, bridge)
    assert_close(bridge[0], exchange[-1])
    assert_close(bridge[1:], exchange[:-1])
    assert_close(full - centred, iso[0, :, 2].sum(-1).expand_as(full))
    assert_close(opened - gap, iso[0, :, 3].sum(-1).expand_as(opened))
