"""Invariants for the training-only physical position loss and its material."""

import itertools
import math

import pytest
import torch

from equisymbol.edges import Parallel, Shapes, align


def test_physical_rectangles():
    table = Shapes.from_tiles([b"\xff", b"\x01", b"\x00", b"\x00"])
    assert table.tiles == (b"\0", b"\1", b"\xff")
    y = table.pack([(), (b"\0",), (b"\1", b"\xff")], 4)
    assert align(y, "last", 3).tolist() == [[0, 0, 0, 0], [1, 0, 0, 0], [3, 2, 0, 0]]
    for row in [[b"\2"], [b"\0"] * 5]:
        with pytest.raises(ValueError):
            table.pack([row], 4)


def test_reverse_prefix_involution():
    rows = [list(x) + [0] * (6 - n) for n in range(7) for x in itertools.product((1, 2), repeat=n)]
    y = torch.tensor(rows)
    assert align(y, "first", 2) is y and align(y, "isolated", 2) is y
    z = align(y, "last", 2)
    assert torch.equal(align(z, "last", 2), y) and torch.equal(y == 0, z == 0)


@pytest.mark.parametrize("bad", [[1, 0, 2], [1, 4, 0], [2, -1, 0]])
def test_no_holes(bad):
    with pytest.raises(RuntimeError):
        align(torch.tensor([bad]), "last", 3)


def test_identical_fixed_width_risk_and_input_gradient():
    torch.manual_seed(19)
    w = Parallel(11, 5, 3).double()
    y = torch.randint(1, 4, (5, 5))
    y[:, 3:] = 0
    h = torch.randn(5, 4, 11, requires_grad=True, dtype=torch.double)
    assert abs(float(w(h, y, mode="first").detach()) - math.log(4)) < 1e-14
    inv = [2, 1, 0, 3, 4]
    v = Parallel(11, 5, 3).double()
    with torch.no_grad():
        for a, b in zip(w.parameters(), v.parameters(), strict=True):
            a.normal_()
            b.copy_(a.view(5, -1)[inv].reshape_as(b))
    lhs, rhs = w(h, y, mode="first"), v(h, y, mode="last")
    torch.testing.assert_close(lhs, rhs, atol=1e-13, rtol=0)
    a = torch.autograd.grad(lhs, h)[0]
    b = torch.autograd.grad(rhs, h)[0]
    torch.testing.assert_close(a, b, atol=1e-13, rtol=0)
    assert a[:, 0].count_nonzero() and not a[:, 1:].count_nonzero()


def test_detached_condition_updates_only_head():
    pen = Parallel(6, 2, 2)
    h = torch.randn(2, 2, 6, requires_grad=True)
    y = torch.tensor([[1, 2], [2, 0]])
    with torch.no_grad():
        pen.map.weight.normal_()
    p = pen.logits(h, mode="first")
    j = h.detach().clone()
    j[:, 1] = float("nan")
    assert torch.equal(p, pen.logits(j, mode="last"))
    pen(h, y, mode="isolated").backward()
    assert h.grad is None
    assert all(x.grad.count_nonzero() for x in pen.parameters())


def test_number_families_and_inverse_operators():
    from research.glyph_law.agreement import sampler as s

    old = list(s.panel.panel())
    fresh = list(s.reserve(old, count=4))
    families = {row["family"] for row in old + fresh}
    assert len(fresh) == 96 and len(families) == 688
    for row in fresh:
        assert row["request"].endswith(("digits only.", "得几？仅写答案。"))
        assert bytes.fromhex(row["family"])[3] < 20
    for j, d, x, y, z, _, ab in s.examples(24):
        op = s.CELLS[j][0]
        assert len(ab) == 2 and len(str(z)) <= 6
        a, b = sorted((x if op in "+*" else z, y))
        assert d == s.panel.family("sum" if op in "+-" else "product", a, b)
        assert d.hex() not in families and d[3] >= 20
        assert s.old.arithmetic(x, op, y) == z


def test_cost_can_favor_either_edge():
    # Constant h. Unconstrained optimal cost is the sum of slot entropies.
    def cost(bank, edge):
        y = align(torch.tensor(bank), edge, 2)
        return sum(float((a != b)) for a, b in zip(*y.tolist()))

    assert [cost([[1, 0], [1, 2]], k) for k in ("first", "last")] == [1, 2]
    assert [cost([[1, 0], [2, 1]], k) for k in ("first", "last")] == [2, 1]
