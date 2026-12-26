import torch
import pytest
from research.twin_print.affinity import Partition

KEY = {0: b"XX01", 1: b"YY", 3: b"XX12", 4: b"ab", 5: b"ac"}


def simple(x):
    a = x[:, list(KEY)].softmax(1)
    loss = -a[[0, 1, 2, 3], [2, 4, 2, 4]].log().mean()
    m = torch.stack((a[:, 0] + a[:, 2], a[:, 1], a[:, 3], a[:, 4]), dim=1)
    return loss, -(m[:2] * m[2:]).sqrt().sum(1).log().mean()


def test_derivative():
    p = Partition(KEY, "cpu")
    x = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)
    got = p.report(x, [3, 5])
    ref = simple(x)
    for a, b in zip(got, ref, strict=True):
        torch.testing.assert_close(a, b, atol=1e-13, rtol=0)
    da, db = (torch.autograd.grad(sum(q), x)[0] for q in (got, ref))
    torch.testing.assert_close(da, db, atol=1e-13, rtol=0)
    assert not da[:, [2, 6]].any()


def test_aggregated_aliases_and_offsets():
    p = Partition(KEY, "cpu")
    x = torch.zeros(2, 7, dtype=torch.float64)
    x[0, 0] = 20
    x[1, 3] = 20
    x[0, 2] = 1e9
    x[1] += 1e3
    a, b = p.report(x, [0])
    assert a > 9 and abs(b) < 1e-12
    x[1, 3] = 1000
    x[1, 4] = 1020
    assert p.report(x, [0])[1] > 8


def test_extreme_finite():
    x = torch.tensor(
        [[1e3, 0, -3, 0, -1e3, -1e4], [-2e3, 0, -3, -3e3, 0, 1e3]], requires_grad=True
    )
    p = Partition(KEY, "cpu")
    ce, h = p.report(x, [5])
    assert h > 200 and torch.isfinite(torch.autograd.grad(h + ce, x)[0]).all()
    with pytest.raises(ValueError):
        p.report(x, [2])
