"""Independent exhaustive checks without any illustrated page or labels."""

from itertools import product
import math

import numpy as np
import pytest
import torch

from equisymbol.glyph_composition import Composer, Scores, bounded, log_mass, mark_law, offsets
from equisymbol.visible_spans import Choice, Table


def literal(ch):
    return (b"a", b"o", b"-").index(ch)


PAL = (b"a", b"o", b"-")


def grouped(x, gate, pointer, combine=True):
    """Materialize all locations without a suffix product or prefix maximum."""
    n = len(x)
    g = gate.exp()
    if n == 1:
        g = g * gate.new_tensor([1, 1, 0, 1, 1, 1])
    g = g / g.sum()
    point, a, b = pointer.exp().unbind(0)
    denom = sum(a[i] * b[j] for i in range(n) for j in range(i + 1, n))
    choices = []

    def record(value, mass, tag, start, width, rank):
        choices.append((value, mass, (tag, start, width), rank))

    record((), g[0], "stop", -1, 0, (0,))
    for i, u in enumerate(x):
        record((u,), g[1] * (point[i] / point.sum()), "copy", i, 1, (1, i))
    for i, u in enumerate(PAL):
        record((u,), g[3 + i], "literal", i, 1, (1, n + i))
    for j in range(1, n):
        for i in range(j):
            record(
                x[i : j + 1],
                g[2] * (a[i] * b[j] / denom),
                "copy",
                i,
                j - i + 1,
                (2, j, -float(a[i].detach()), i),
            )
    buckets = {}
    for idx, (value, mass, origin, rank) in enumerate(choices):
        code = value if combine else idx
        if code not in buckets:
            buckets[code] = [mass, origin, rank, 1]
        else:
            buckets[code][0] = buckets[code][0] + mass
            buckets[code][3] += 1
    return buckets


def winner(buckets):
    p, o, rank, n = min(buckets.values(), key=lambda x: (-float(x[0].detach()), x[2]))
    return Choice(*o, float(p), n)


def test_table_exact():
    rng = np.random.default_rng(751)
    for n in range(1, 9):
        for x in product((b"a", b"unknown"), repeat=n):
            seen = Table(x, PAL)
            cuts, left, right = seen.index
            for combine in (False, True):
                gate = rng.uniform(-12, 12, size=6)
                ptr = rng.uniform(-12, 12, size=(3, n))
                dense = grouped(x, torch.tensor(gate), torch.tensor(ptr), combine)
                assert math.isclose(sum(float(v[0]) for v in dense.values()), 1, abs_tol=2e-14)
                a = seen.choose(gate, ptr, combine=combine)
                b = winner(dense)
                assert (a.kind, a.start, a.width, a.alternatives) == (
                    b.kind,
                    b.start,
                    b.width,
                    b.alternatives,
                )
                assert math.isclose(a.mass, b.mass, rel_tol=2e-14)
                if combine:
                    assert len(cuts) == len([1 for v in dense.values() if v[-1] > 1 and v[1][2] > 1])
                    assert (
                        len(left)
                        == len(right)
                        == sum(v[-1] for v in dense.values() if v[-1] > 1 and v[1][2] > 1)
                    )


def test_repeat_beats_individual():
    # Best pair xy actually loses to the overlapping repeated xx.
    t = Table([b"x", b"x", b"x", b"y"], PAL)
    g = [-12, -12, 12, -12, -12, -12]
    m = np.array([[0, 0, 0, 0], [0, 0, 0.1, 0], [0, 0, 0, 0.1]])
    a = t.choose(g, m, combine=False)
    b = t.choose(g, m)
    assert (a.start, a.width) == (2, 2)
    assert (b.start, b.width, b.alternatives) == (0, 2, 2)
    assert b.mass > a.mass > 0


def test_physical_equalities():
    # Two distinct raw drawings cannot merge because an optical feature collided.
    t = Table([b"a", b"a", b"x", b"xx"], PAL)
    g = [-0.5, 0.2, -6, 0, -2, -1]
    p = np.zeros((3, 4))
    b = t.choose(g, p)
    assert b.kind == "copy" and b.start == 0 and b.width == 1 and b.alternatives == 3
    assert t.choose(g, p, combine=False).kind == "literal"
    assert sorted(t.multiplicity) == [1, 1, 1, 1, 3]
    with pytest.raises(ValueError):
        t.choose([np.nan] * 6, p)
    with pytest.raises(ValueError):
        Table([], PAL)
    with pytest.raises(ValueError):
        Table([b"x"], [b"a", b"a"])


def test_ties():
    g = np.array([-12, -12, 12, -12, -12, -12])
    uniform = np.ones((3, 8))
    for x in [(b"e", b"b", b"a", b"c") * 2, tuple(range(8)), (0, 1, 1, 2, 3, 1, 2, 1)]:
        b = winner(grouped(x, torch.tensor(g.astype(float)), torch.tensor(uniform)))
        a = Table(x, PAL).choose(g, uniform)
        assert (a.start, a.width, a.alternatives) == (b.start, b.width, b.alternatives)


@pytest.mark.parametrize("same", [True, False])
def test_teacher_and_gradients(same):
    torch.manual_seed(901)
    x = (b"a", b"y", b"a", b"y", b"a", b"y")
    width = []
    start = []
    num = []
    lit = []
    exact = []
    out = [(), (b"a",), (b"y",), (b"o",), x[:2], x[1:4], x]
    t = len(out)
    gate = torch.randn((t, 6), requires_grad=True)
    pointer = torch.randn((t, 3, len(x) + 4), requires_grad=True)
    for i, word in enumerate(out):
        words = grouped(x, bounded(gate[i]), bounded(pointer[i, :, : len(x)]), same)
        k = len(word)
        options = [j for j in range(len(x)) if k > 0 and x[j : j + k] == word]
        literal_no = literal(word[0]) if k == 1 and word[0] in PAL else -1
        width.append(k)
        start.append(options + [0] * (len(x) - len(options)))
        num.append(len(options))
        lit.append(literal_no)
        if same:
            probability = words[word][0]
        else:
            origin = (
                ("stop", -1, 0)
                if not k
                else ("copy", options[0], k)
                if options
                else ("literal", literal_no, k)
            )
            probability = next(v[0] for v in words.values() if v[1] == origin)
        exact.append(probability.log())
    direct = torch.stack(exact)
    valid = torch.arange(pointer.shape[-1])[None] < len(x)

    def labels(c):
        return torch.tensor([c])

    law = log_mass(
        Scores(bounded(gate)[None], bounded(pointer)[None]),
        valid,
        labels(width),
        labels(start),
        labels(num),
        labels(lit),
        combine=same,
    )[0]
    torch.testing.assert_close(direct, law, rtol=2e-6, atol=2e-6)
    grad0 = torch.autograd.grad(direct.sum(), (gate, pointer))
    grad1 = torch.autograd.grad(law.sum(), (gate, pointer))
    for a, b in zip(grad0, grad1):
        torch.testing.assert_close(a, b, rtol=3e-6, atol=3e-6)
    assert not grad1[1][..., len(x) :].count_nonzero()


def test_singleton_and_long_normalization():
    gate = torch.zeros(2, 1, 6)
    ptr = (
        torch.tensor([[12.0, -12.0, 12.0], [-12.0, 12.0, 12.0], [-12.0, -12.0, -12.0]])
        .view(1, 1, 3, 3)
        .expand(2, 1, 3, 3)
    )
    valid = torch.arange(3)[None] < torch.tensor([[1], [2]])
    g, p, _, _, z = mark_law(Scores(gate, ptr), valid)
    assert torch.isneginf(g[0, 0, 2]) and p[0, 0, 0] == 0
    assert abs(float(z[1, 0]) + 24) < 1e-6
    assert torch.isfinite(z).all()


def test_padding_causality_and_visible_history():
    torch.manual_seed(42)
    net = Composer().eval()
    assert sum(p.numel() for p in net.parameters()) == 1516966
    obs = torch.randn(1, 16, 384)
    obs[:, 6:9] = obs[:, 2:5]
    obs[:, 10] = obs[:, 5]
    w = torch.tensor([[3, 1]])
    count = torch.tensor([12])

    def past(i, j):
        sampled = offsets(w) + torch.tensor([[[i], [j]]])
        return obs[0, sampled]

    h1 = net.visible(past(2, 5), w)
    h2 = net.visible(past(6, 10), w)
    assert torch.equal(h1, h2)
    f = net.encode(obs, count)
    a = net.decode(f, h1)
    b = net.decode(f, h2, True)
    c = net(obs[:, :12], count, past(6, 4), w)
    torch.testing.assert_close(a.gate[:, -1], b.gate[:, 0])
    torch.testing.assert_close(a.pointer[:, -1], b.pointer[:, 0])
    torch.testing.assert_close(a.gate[:, :2], c.gate[:, :2])
    torch.testing.assert_close(a.pointer[:, :2, :, :12], c.pointer[:, :2])
    assert not torch.equal(a.gate[:, -1], c.gate[:, -1])
