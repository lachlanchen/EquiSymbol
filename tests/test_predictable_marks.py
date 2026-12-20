import math
from itertools import product
import pytest
import torch
from equisymbol.visual_dialogue import residual_grid as g


def test_geometry_and_scan_ties():
    for h, w in product(range(1, 22), repeat=2):
        k = g.count(h, w)
        a = g.stencil(h, w)
        n = h * w
        anchors = [i for i in range(n) if i // w % 2 == 0 and i % w % 2 == 0]
        assert a.anchors.tolist() == anchors
        assert set(a.corners.flatten().tolist()) <= set(anchors)
        assert a.checker.tolist() == [i for i in range(n) if (i // w + i % w) % 2 == 0]
        assert g.count(h, w) == (n if n <= 64 else len(a.checker))
        assert a.indices(torch.zeros(len(a.hidden)), k).tolist() == sorted(
            anchors + a.hidden.tolist()[: k - len(anchors)]
        )
        x, y = g.smaller(h, w)
        assert x * y <= k
        if n <= 64:
            assert (x, y) == (h, w)
        else:

            def energy(i, j):
                return (
                    math.log(i * math.sqrt(2) / h) ** 2
                    + math.log(j * math.sqrt(2) / w) ** 2
                )

            assert energy(x, y) == pytest.approx(
                min(
                    energy(i, j)
                    for i in range(1, h + 1)
                    for j in range(1, w + 1)
                    if i * j <= k
                )
            )


def test_predictor_blind_to_the_withheld_vectors():
    x = torch.randn(90, 8, requires_grad=True)
    d = g.stencil(9, 10)
    model = g.Predictor(8, 7, 6)
    a, b, truth = d.examples(x)
    assert torch.equal(a.mean(1), model(a, b))
    with torch.no_grad():
        model.correct[-1].weight.normal_()
    guess = model(a, b)
    grad = torch.autograd.grad(guess.square().sum(), x, retain_graph=True)[0]
    assert grad[d.hidden].abs().max() == 0 and grad[d.anchors].abs().sum() > 0
    (guess - truth.detach()).square().mean().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    y = x.detach().clone()
    y[d.hidden] *= -5
    assert torch.equal(model(*d.examples(y)[:2]), guess)


def test_bits_and_corner_addresses():
    d = g.stencil(4, 4)
    by = {
        int(k): (a.tolist(), b.tolist())
        for k, a, b in zip(d.hidden, d.corners, d.flags, strict=True)
    }
    assert by[1] == ([0, 2, 0, 2], [0, 1, 0, 0])
    assert by[5] == ([0, 2, 8, 10], [1, 1, 0, 0])
    assert by[7] == ([2, 2, 10, 10], [1, 1, 0, 1])
    assert by[13] == ([8, 10, 8, 10], [1, 1, 1, 0])
    assert by[15] == ([10] * 4, [1] * 4)


def test_same_budget_and_distinct_selection():
    grid = (1, 18, 18)
    x = torch.ones(81, 4)
    x[79, :] = -1
    linear = g.positions(x, grid, "linear")
    assert 79 in linear and 79 not in g.positions(x, grid, "grid")
    assert len(linear) == len(g.positions(x, grid, "grid")) == 41
    assert torch.equal(linear, g.positions(x, grid, "predict", g.Predictor(4, 7, 8)))
    assert torch.equal(torch.arange(64), g.positions(x[:64], (1, 16, 16), "predict"))
    with pytest.raises(ValueError):
        g.positions(x, grid, "predict")
    with pytest.raises(ValueError):
        g.size((1, 12, 17))
    with pytest.raises(ValueError):
        g.positions(x, grid, "oracle")
