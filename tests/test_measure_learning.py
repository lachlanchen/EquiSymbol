import numpy as np
import pytest
import torch
from research.ink_span import optics
from research.glyph_measure import loss, course
from equisymbol.ink_span.eye import Eye
from equisymbol.glyph_measure import transport


def pictures():
    torch.manual_seed(1991)
    shape = (9, 49)
    bank = optics.Bank(
        torch.randint(0, 256, (*shape, 32, 32), dtype=torch.uint8),
        torch.randint(4, 33, shape),
        None,
        None,
    )
    return course.place(bank, torch.randint(0, 49, (5, 24)), torch.arange(5) < 3)


def test_unequal():
    series = course.order(345, 11, 672)
    assert np.array_equal(series, course.order(345, 11, 672))
    assert (series < 0).sum() == 327
    np.testing.assert_array_equal(np.sort(series[series >= 0]), np.arange(345))
    assert not np.array_equal(series, course.order(345, 12, 672))
    with pytest.raises(ValueError):
        course.order(12, 45, 12)


def test_centres():
    actual = pictures()
    sites, weights = loss.truth(actual, "flow")
    for j in range(len(sites)):
        indices = sites[j].flatten()
        assert (indices.diff() > 0).all()
        w = weights[j].flatten()
        array = torch.zeros(optics.WIDTH // 4).scatter_(0, indices, w)
        t = transport(array.numpy())
        assert t.count == 24
        pos = t.mean(np.arange(len(array)) * 4 + 1.5)
        left = 4 * actual["site"][j] + actual["shift"][j] - actual["width"][j] // 2
        np.testing.assert_array_equal(
            pos, (left + (actual["width"][j] - 1) * 0.5).numpy()
        )


def test_backward():
    torch.manual_seed(107)
    err = torch.randn(2, 41, dtype=torch.double).requires_grad_()
    a, b = loss.risk(err, torch.zeros_like(err))
    dy = torch.autograd.grad(0.5 * a + 2 * b, err)[0]
    torch.testing.assert_close(dy, loss.gradient(err.detach()), atol=1e-13, rtol=0)


@pytest.mark.parametrize("kind", ["point", "density", "flow"])
def test_loss(kind):
    data = pictures()
    eye = Eye(49)
    objective, row = loss.objective(eye, data, kind, amp=False)
    assert (
        row.shape == (len(loss.STATS),)
        and row[-1] == 0
        and row[-2] == 1
        and row[-3] <= 960
    )
    objective.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in eye.parameters()
    )
