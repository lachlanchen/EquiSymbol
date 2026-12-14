from itertools import product
import torch
import pytest
from radial.stream_scalar import RADIX, SIZE, split, join, letters, ScalarLayer, modes
from research.train_stream_scalar import learn, objective


def test_every_address():
    for index, z in enumerate(product(*map(range, RADIX))):
        u = index if index < 0xD800 else index + 2048
        assert join(z) == u and split(u) == z
    assert index + 1 == SIZE and u == 0x10FFFF
    text = " \tA東𝄞𐀀𒀭"
    assert letters(list(map(lambda c: split(ord(c)), text))) == text


def test_invalid_scalars_and_ties():
    for v in (0xD800, 0xDFFF, -1, 0x110000, False):
        with pytest.raises(ValueError):
            split(v)
    for v in ((1, 2), (0, 96, 1), (181, 0, 0), (-1, 0, 0), (False, 1, 1)):
        with pytest.raises(ValueError):
            join(v)
    digits, p = modes(torch.zeros(2, 341))
    assert not digits.any() and torch.allclose(p.exp() * SIZE, torch.ones(2), atol=1e-6)


def test_prior_gradient():
    torch.manual_seed(5)
    z = torch.randn(3, 341, requires_grad=True)
    y = torch.tensor([0, 1, -100])
    table = torch.tensor([split(0), split(0x10FFFF)])
    loss, tally = objective(z, y, table)
    assert int(tally[0]) == 2
    loss.backward()
    assert not z.grad[2].any()
    result = 0.0
    for i in range(2):
        a, b, c = z[i].detach().split(RADIX)
        p = torch.einsum("i,j,k->ijk", a.softmax(0), b.softmax(0), c.softmax(0))
        assert torch.isclose(p.sum(), torch.ones(()), rtol=1e-6)
        result -= p[tuple(table[i])].log() / 2
        top, _ = modes(z[i])
        assert p.max() == p[tuple(top)]
    assert torch.allclose(loss, result)


def test_gradient_and_dimensions():
    net = ScalarLayer()
    x = torch.randn(4, 5, 384)
    mask = torch.ones(4, 5, dtype=torch.bool)
    ones = torch.randn(6, 1, 384)
    labels = torch.randint(0, 3, (26,))
    table = torch.tensor([split(v) for v in (61, 60318, 66001)])
    loss, stat, marks = learn(net, (x, mask, ones, labels, None), table)
    loss.backward()
    assert stat[0] == 26 and marks is None and loss.isfinite()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    assert net.sizes()["readout"] == 341 * 193
