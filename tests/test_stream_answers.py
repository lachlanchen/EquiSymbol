import itertools
from collections import defaultdict

import numpy as np
import torch
import pytest
from PIL import Image
from radial.stream_answers import Answers, respond, Narrow
from radial.stream_drawing import Memory
from radial.stream_folio import Glyph, Folio
from research.stream_address_objective import labels, log_address


def brute(path, order):
    a = []
    previous = None
    for frame in path:
        if frame >= 2 and frame != previous:
            a.append(order[frame - 2])
        previous = frame
    if a:
        return tuple(a)
    return tuple(sorted(order)) if 1 in path else ()


def test_variants_exact():
    g = np.random.default_rng(591)
    count = 0
    for k in range(1, 4):
        for n in range(1, 6):
            for _ in range(5):
                order = g.permutation(k).tolist()
                ps = g.dirichlet(np.arange(1, k + 3) * 0.25, size=n)
                a = Answers(ps, range(k), order)
                dist = defaultdict(float)
                for path in itertools.product(range(k + 2), repeat=n):
                    v = np.prod(ps[range(n), path])
                    dist[brute(path, order)] += float(v)
                assert abs(sum(dist.values()) - 1) < 2e-12
                for seq, v in dist.items():
                    assert abs(a.mass(seq) - v) < 3e-14
                d = a.search()
                best = max(dist, key=dist.get)
                assert d.resolved and d.ids == best
                assert abs(d.mass - dist[best]) < 4e-14
                assert max(v for k, v in dist.items() if k != best) <= d.competitor + 3e-14
                count += 1
    assert count == 75


def test_plain_and_alias_change_mode():
    # Whole and named routes give the same reply because the column has one sign.
    a = Answers(np.array([[0.42, 0.3, 0.28]]), [6])
    assert a.greedy() == () and a.search().ids == (6,)
    assert abs(a.search().column_alias - 0.28) < 1e-10
    assert a.by_type() == ()
    b = Answers([[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 1, 0]], [4, 7])
    assert b.search().ids == (4, 4) and b.greedy() == (4, 4)
    assert Answers([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]], [5, 7]).search().ids == (5, 7)


def test_tie_and_limit():
    a = Answers([[0, 0, 0.5, 0.5]], [8, 3], [8, 3])
    assert a.search().ids == (3,) and a.search().competitor == 0.5
    assert a.search().resolved
    assert not a.search(0).resolved
    with pytest.raises(ValueError):
        a.search(257)
    with pytest.raises(ValueError):
        Answers([[0, 0.1, 0.7, 0.1]], [8, 3])
    with pytest.raises(ValueError):
        Answers([[0, 0, 0.5, 0.5]], [8, 8])


def test_address_loss_and_gradient():
    orders = [[1, 0], [0, 1], [0, 1], [6, 3], [3, 8], [7, 9]]
    seqs = [(1,), (), (3,), (3, 2), (1,), (2, 2)]
    n = [3, 2, 4, 3, 1, 4]
    target = labels(seqs, orders, n)
    torch.manual_seed(101)
    x = torch.randn(len(n), 4, 4, dtype=torch.float64, requires_grad=True)
    got = log_address(x, torch.tensor(n), target)
    p = x.softmax(-1)
    sums = []
    for i, (seq, order, t) in enumerate(zip(seqs, orders, n, strict=True)):
        want = tuple(sorted(order)) if seq == (1,) else tuple(order[j - 2] for j in seq)
        good = [
            p[i, range(t), path].prod()
            for path in itertools.product(range(4), repeat=t)
            if brute(path, order) == want
        ]
        sums.append(torch.stack(good).sum().log())
    correct = torch.stack(sums)
    assert torch.allclose(got, correct, atol=5e-14, rtol=0)
    a = torch.autograd.grad(got.sum(), x)[0]
    b = torch.autograd.grad(correct.sum(), x)[0]
    assert torch.allclose(a, b, atol=5e-14, rtol=0)


def test_narrow_and_direct():
    net = Narrow(2)
    x = torch.randn(3, 7, 16, 16)
    assert net(x, torch.tensor([5, 4, 7])).shape == (3, 7, 4)
    src = Folio(tuple(Glyph.from_image(Image.new("L", (13 + i, 15), 33 * i)) for i in range(2)))
    mem = Memory(src, [0, 1], torch.eye(2, dtype=torch.float64))

    def move(field):
        return torch.stack([mem.keys.code(i) for i in (3, 1, 3)]) * 10

    out = respond(mem, torch.zeros(3, 4), edit=move)
    assert out.indices == (1, 1) and out.mode.resolved and out.same_path is None
    assert out.visual == src.take((1, 1))
    assert out.receipt()["scheme"] == "mass"
    assert out.answer_mass == out.mode.mass
