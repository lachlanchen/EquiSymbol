import numpy as np
import torch
import pytest

from .learning import schedule, signature, optimizer, train, totals, weight, rate
from .test_reader import fixture
from .initialize import Reader
from research.question_change.paths import INDEX


def test_training():
    torch.manual_seed(233)
    net = Reader(16, twelve=True)
    opt = optimizer(net)
    field = fixture()
    rows = (field, torch.tensor([[0], [96]]), 1)
    sample = net.book.centers.detach().clone()
    old = net.extra[-1].out.weight.detach().clone()
    first = train(net, opt, rows, 1, 3, 1.0)
    assert not torch.equal(net.book.centers, sample)
    assert not torch.equal(net.extra[-1].out.weight, old)
    extra = net.extra[-1].out.weight.detach().clone()
    second = train(net, opt, rows, 2, 3, 0.0)
    assert torch.equal(net.extra[-1].out.weight, extra)
    result = totals(first + second, 2)
    assert result["questions"] == 4 and result["pairs"] == 2
    assert result["used"] == 30 and result["alpha"] == 0.5
    assert weight(0, 99) == 1 and weight(99, 99) == weight(100, 99) == 0
    assert rate(100, 100) == pytest.approx(0.1)


def test_schedule():
    rng = np.random.default_rng(90)
    table = np.zeros(3000, INDEX)
    table["q"] = rng.integers(8, 60, len(table))
    table["p"] = rng.integers(1, 900, len(table))
    table["count"] = rng.integers(1, 7, len(table))
    pairs = np.arange(1100).reshape(-1, 2)
    table["p"][pairs[:, 1]] = table["p"][pairs[:, 0]]
    lengths = np.minimum(table["q"] + table["p"], rng.integers(9, 961, len(table)))
    a, b, c = (schedule(table, pairs, lengths, e) for e in (0, 1, 2))
    assert len(a) == len(b) == len(c)
    assert len({signature(x) for x in (a, b, c)}) == 3
    expected = set(map(tuple, pairs))
    for pack in a:
        assert len(pack.ids) * pack.tokens <= 12288
        for j in pack.ids:
            assert lengths[j] <= pack.tokens and table["q"][j] + table["p"][j] <= pack.width
        for i in range(0, 2 * pack.pairs, 2):
            expected.remove(pack.ids[i : i + 2])
    assert not expected
