"""Exact small checks before real training or transfer testing."""

import numpy as np
import pytest
import torch
from equisymbol import visual_grid as g, paired_type as p
from equisymbol.script_twins.addresses import assign, table
from equisymbol.script_twins.vision import Branch
from research.paired_type import loss
from research.script_twins.objective import encode


def law():
    torch.manual_seed(7)
    m = Branch([i == 3 for i in range(g.N)]).double()
    with torch.no_grad():
        m.style.weight.normal_(0, 0.25)
    return m


def test_mode_surviving_split_and_unsplit_identity():
    m = law()
    h = torch.randn(1, 192, dtype=torch.double)
    with torch.no_grad():
        # One split product has mass 0.6. The next product at 0.4 wins.
        a = torch.full((1, g.ROWS), -torch.inf, dtype=h.dtype)
        b = torch.full((1, g.COLS), -torch.inf, dtype=h.dtype)
        a[0, 0] = 0
        b[0, 3:5] = torch.tensor([0.6, 0.4], dtype=h.dtype).log()
        m.axes = lambda h: (a, b)
        m.style.weight.zero_()
        m.style.bias.zero_()
        assert m.branch_max(h)[1].item() == 4
        m.style.bias.fill_(2)
        assert m.branch_max(h)[1].item() == 3 + g.N
        assert m.dense(h)[0, 4] == b[0, 4]


def test_mass_and_packed_ctc_gradient():
    m = law()
    h = torch.randn(2, 4, 192, dtype=torch.double, requires_grad=True)
    r = torch.randn(2, 4, g.EXT + 1, dtype=torch.double, requires_grad=True)
    p0 = p.normalized(r)
    old = g.EXT + 3
    new = old + g.N
    labels = np.array([[3, old, new, old], [2, 1, 1, 0]], dtype="i4")
    batch = encode(labels, "cpu", m.split)
    split = m.dense(h)
    parent = p.Refinement.dense(m, h)
    torch.testing.assert_close(
        split.exp().sum(-1), torch.ones_like(h[..., 0]), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(split.exp().view(2, 4, 2, g.N).sum(-2), parent.exp())
    full = torch.cat([p0[..., : g.EXT], p0[..., g.EXT :] + split], -1)
    assert torch.equal(batch.order, torch.tensor([1, 2, 1, 1, 1], dtype=torch.int32))
    sparse = loss.nll(p0, h, m, batch)
    # A dense oracle on the entire nonzero alphabet, without the packing trick.
    subset = full[..., : g.SIZE + 4]
    subset = torch.cat([subset[..., : g.SIZE], subset[..., -1:]], -1)
    target = torch.tensor([old, g.SIZE, old, 1, 1], dtype=torch.long)
    dense = loss.ctc(subset, target, batch.length)
    torch.testing.assert_close(sparse, dense, rtol=1e-11, atol=1e-11)
    params = [r, h, *m.parameters()]
    dp = torch.autograd.grad(sparse.sum(), params, retain_graph=True)
    dq = torch.autograd.grad(dense.sum(), params)
    for v, w in zip(dp, dq, strict=True):
        assert v.isfinite().all()
        torch.testing.assert_close(v, w, rtol=1e-10, atol=1e-10)
    assert dp[-2].norm().item() > 0


def test_identical_parent_distinct_adjacent_frames():
    m = law()
    h = torch.zeros(1, 2, 192, dtype=torch.double)
    p0 = p.normalized(torch.zeros(1, 2, g.EXT + 1, dtype=torch.double))
    x = g.EXT + 3
    b = encode(np.array([[2, x, x + g.N]]), "cpu", m.split)
    v = loss.nll(p0, h, m, b)
    expected = -2 * p0[0, 0, g.EXT] - m.dense(h)[0, 0, 3] - m.dense(h)[0, 1, g.N + 3]
    torch.testing.assert_close(v[0], expected)
    b = encode(np.array([[2, x, x]]), "cpu", m.split)
    assert loss.nll(p0, h, m, b).isinf().all()
    with pytest.raises(ValueError, match="outside"):
        encode(np.array([[1, g.SIZE + 2]]), "cpu", m.split)


def test_address_order_and_single_pass():
    grid = g.Grid((), (), {"发": 96, "臺": 97, "台": 98, "后": 99}, 999)
    x = assign(
        grid,
        set("發髮臺台後"),
        table("發\t发\n髮\t发\n臺\t台\n後\t后 台"),
        table("发\t髮 發"),
    )
    assert x.new == {"发": "髮"} and x.codes["臺"] == 97 and x.codes["髮"] == 96 + g.N
    assert x.body("發髮臺後") == "發发台後"
