from itertools import combinations
from string import ascii_lowercase

import numpy as np
import pytest
import torch

from equisymbol import number_places as p
from equisymbol import numerical_vision as m
from equisymbol.phrase_reader import Field, Reader


def test_order_statistics_and_grouping():
    line = "On Jul 2, 1,023.625 and ten, ONE 23–10 2,000,000"
    pieces = list(p.scan(p.spelling(line)))
    assert [p.decimal(x.value) for x in pieces] == [
        "2",
        "1023.625",
        "10",
        "1",
        "23",
        "10",
        "2000000",
    ]
    for a in pieces:
        assert p.number(line[a.start : a.stop].lower()) == a.value
    x = [6, 3, 6, 0]
    r = p.ranks(x)
    assert np.array_equal(r, p.ranks([v**3 + 99 for v in x]))
    np.testing.assert_array_equal(r[0, :4], r[2, :4])
    assert np.array_equal(r[:, 2:4], [[0, 1], [0, 0], [0, 1], [1, 0]])
    assert p.ranks([]).shape == (0, p.ORDER_DIM)
    assert p.reference("20.125") == 20125000
    assert p.reference("NaN") is None and p.reference("0.0000002") is None
    assert p.number("2.0000001") is None
    assert p.decimal(-121002000) == "-121.002"
    for x in ("1", "9.95", "15.64", "0", "100.00", "9999999999.999999"):
        assert p.reference(p.decimal(p.number(x))) == p.number(x)


def test_reader_observes_the_same_shapes():
    chars = p.KNOWN
    keys = np.random.default_rng(804).permutation(len(chars)) + 1
    index = p.Projection(keys)
    line = ascii_lowercase + " 12345 " + chars + " 12-9"
    points = [keys[chars.index(c)] if c in chars else 0 for c in line]
    assert index(points) == p.spelling(line)
    keys[1] = keys[0]
    with pytest.raises(ValueError):
        p.Projection(keys)


def test_pair_and_operation_law():
    for n in (0, 1, 4, 80):
        a = np.arange(n) ** 2 * p.SCALE
        routes = p.actions(a)
        assert len(routes[-1][0]) == len(list(combinations(range(n), 2)))
        assert all(a[k] <= 100 * p.SCALE for k in routes[2][0])
        for k, (ids, outputs) in enumerate(routes, 1):
            for i, x in zip(ids, outputs, strict=True):
                assert p.witness(k, int(i), a)[1] == x
    for k, i in ((p.REST, 1), (p.GAP, 0), (p.TOTAL, 2), (p.READ, 4)):
        with pytest.raises(ValueError):
            p.witness(k, i, [5, 190 * p.SCALE])


def test_pool_keeps_best_witness():
    values = [4 * p.SCALE, 13 * p.SCALE, 13 * p.SCALE]
    weights = [
        np.zeros(p.LITERALS),
        np.zeros(3),
        np.zeros(3),
        np.zeros((3, 3)),
        np.zeros((3, 3)),
    ]
    weights[3][0, 1] = 0.23
    weights[3][0, 2] = 0.27
    weights[0][17] = 0.1
    q = (77, 0.4, 0.4)
    assert p.choose(q, weights, values, pool=False).kind == p.QUOTED
    assert p.choose(q, weights, values, execute=False).kind == p.QUOTED
    r = p.choose(q, weights, values)
    assert r.slot == 2 and r.kind == p.TOTAL and r.value == 17 * p.SCALE
    assert r.mass == pytest.approx(0.6) and r.witness_mass == pytest.approx(0.27)


def sample():
    # The first two views belong to one document. Its two operands are in
    # different windows and each belongs to just one owning interval.
    torch.manual_seed(703)
    torch.set_num_threads(1)
    field = Field(
        torch.randint(5, 32, (3, 11)),
        torch.arange(10)[None, :].expand(3, -1),
        torch.randn(3, 10, 384),
        torch.rand(3, 10, 18),
        torch.tensor([[2, 8]] * 3),
    )
    scene = m.Scene(
        torch.tensor([[0, 1], [2, -1]]),
        torch.tensor([[0, 1], [-1, -1]]),
        torch.tensor([[2, 6], [0, 0]]),
        torch.tensor([[3, 7], [0, 0]]),
        torch.randn(2, 2, p.ORDER_DIM),
        torch.tensor([[True, True], [False, False]]),
    )
    bounds = torch.tensor([[0, 5], [3, 8], [0, 8]])
    return field, bounds, scene


def test_gradient_and_joint_mass():
    f, b, s = sample()
    model = m.Reader(Reader(32), order=True)
    r = model(f, b, s)
    assert r.log_kind[1, 2:].exp().sum().item() == 0
    torch.testing.assert_close(r.log_kind.exp().sum(1), torch.ones(2))
    torch.testing.assert_close(r.log_view.exp().sum(1), torch.ones(2))
    for y in r[2:]:
        assert torch.isfinite(y.exp()).all()
        assert y[0].exp().sum().item() == pytest.approx(1, abs=2e-6)
    t = torch.tensor([[m.INTERVAL * 2], [-1], [m.INTERVAL * 4]])
    values = torch.tensor([[8, 9], [0, 0]]) * p.SCALE
    targets = torch.tensor([17 * p.SCALE, -1])
    loss = m.objective(r, s, t, values, targets)
    prob = r.log_kind.exp()
    a = (
        prob[0, 4]
        + prob[0, 1] * r.log_literal[0, 17].exp()
        + prob[0, 0] * (r.log_view[0, 0] + r.log_quote[0, m.INTERVAL * 2]).exp()
    )
    torch.testing.assert_close(-loss[0], a.log())
    loss.sum().backward()
    assert all(
        w.grad is not None and w.grad.isfinite().all() for w in model.parameters()
    )
    assert model.coordinate.weight.grad.abs().max() > 0


def test_places_blind_to_rank():
    field, bounds, scene = sample()
    model = m.Reader(Reader(32), order=False).eval()
    with torch.no_grad():
        a = model(field, bounds, scene)
        b = model(field, bounds, scene._replace(rank=scene.rank * 100))
        assert all(torch.equal(x, y) for x, y in zip(a, b))
        model.order = True
        other = model(field, bounds, scene)
        assert not torch.equal(a.log_kind, other.log_kind)
