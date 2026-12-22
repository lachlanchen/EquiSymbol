"""Exact physical integration, worst-case mixtures and equal training conditions."""

import numpy as np
import torch
import pytest

from equisymbol.visual_dialogue import surround_reading as m, word_binding
from research.surround_reading import study as s, fit
from research.word_binding import fit as previous


def areas(bounds, n):
    boxes = torch.tensor(bounds, dtype=torch.float64)
    return m.coverage(boxes[None], n)


def test_pixel_fraction_and_fallback():
    a = areas([[1 / 8, 1 / 8, 3 / 8, 3 / 8], [1, 0, 1, 0], [0, 0, 1, 1]], 4)
    assert a.missed.tolist() == [[False, True, False]]
    assert a.h[0, 0].view(4, 4)[:2, :2].tolist() == [[0.25, 0.25], [0.25, 0.25]]
    assert a.h[0, 0].sum() == 1
    assert a.h[0, 1, 3] == 1 and a.h[0, 1].sum() == 1
    assert a.h[0, 2].sum() == 16
    for name in m.ARMS:
        x, y = m.rows(a, name)
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        assert torch.allclose(
            x.sum(-1), torch.full_like(x[:, :, 0], float(name != "marks"))
        )
        assert y.sum(-1).abs().max() < 1e-11
    b = areas([[0, 0, 0.25, 0.25]], 8)
    assert b.keep[0, 0].sum() == 16 and b.h.sum() == 4 and torch.all(b.h <= b.keep)


def test_solve_minimax_and_constants():
    torch.manual_seed(348)
    a = areas([[0.04, 0.53, 0.87, 0.74], [0, 0, 1, 1], [0.27, 0.006, 0.33, 0.021]], 8)
    x = torch.randn(1, 64, 5, dtype=torch.double)
    field = m.project(x, a, "separation")
    shift = m.project(x + 1.5, a, "separation") - field
    assert torch.allclose(shift[..., :5], torch.full_like(shift[..., :5], 1.5))
    assert shift[..., 5:].abs().max() < 1e-12
    _, w, D = m.filters(a.h, a.keep)
    for i in range(3):
        valid = a.keep[0, i].bool()
        h = a.h[0, i, valid].numpy()
        mat = np.stack([np.ones_like(h), h], 1)
        check = np.linalg.solve(
            mat.T @ mat + np.diag([0.0, 1.0]), mat.T @ x[0, valid].numpy()
        )
        np.testing.assert_allclose(field[0, i].numpy(), check.ravel(), atol=1.0e-10)
        scale = D[0, i].item()
        coeff = w[0, i, valid].numpy()
        risk = ((coeff @ h) - 1) ** 2 + coeff @ coeff
        assert risk == pytest.approx(1.0 / scale, abs=1.0e-12)
        for sign in (-1.0, 1.0):
            d = sign / np.sqrt(scale)
            e = -d * (h - h.mean())
            obs = -h.mean() * d + h * d + e
            np.testing.assert_allclose(obs, 0.0, atol=1.0e-12)
            assert d**2 + e @ e == pytest.approx(1.0)
            assert (coeff @ obs - d) ** 2 == pytest.approx(1.0 / scale)
    assert D[0, 1].item() == 1 and torch.count_nonzero(w[0, 1]) == 0


def test_direction_and_rotation():
    n = m.GRID
    scene = torch.zeros(1, 2, m.prior.VISUAL + 20)
    scene[..., m.prior.VISUAL : m.prior.VISUAL + 4] = torch.tensor(
        [[0, 0, 1 / n, 1 / n], [1 - 1 / n, 1 - 1 / n, 1, 1]]
    )
    grid = torch.zeros(1, n * n, m.D)
    grid[0, 0, :] = 5.0
    x = m.context(grid, scene)
    y = m.context(grid, scene, rotate=True)
    assert torch.equal(x.flip(1), y) and not torch.equal(x, y)
    assert m.context(grid, scene, "marks").abs().max() == 0
    u = m.context(grid, scene, "photograph")
    assert torch.equal(u[0, 0], u[0, 1])
    with pytest.raises(ValueError):
        m.context(grid, scene, "oracle")


def fixture():
    n, f, d = 4, 5, m.prior.VISUAL
    crops = torch.randn(n, f, d + 20) * 0.03
    crops[..., d : d + 4] = torch.tensor([0.0, 0.0, 0.4, 0.8])
    return dict(
        scene=crops,
        question=torch.randn(n, 3, d) * 0.03,
        slot=torch.arange(n),
        count=torch.tensor([5, 5, 2, 4]),
        length=torch.tensor([3, 1, 2, 0]),
        index=torch.tensor([1, 2, 0, 3]),
        best=torch.ones(n),
    )


def test_marks_control_and_fitted_schedule():
    torch.set_num_threads(1)
    torch.manual_seed(55)
    control = word_binding.Choice().eval()
    torch.manual_seed(55)
    model = m.Reader().eval()
    data = fixture()
    x = torch.zeros(4, 5, 2 * m.D)
    obs = x.clone()
    obs[:, :, : m.D] = torch.randn(4, 5, m.D)
    items = fit.pair(data, x, torch.arange(4))
    with torch.inference_mode():
        assert torch.equal(control(*items[:4]), model(*items[:5]))
    assert previous.digest(previous.schedule(11129)) == previous.digest(
        fit.batches(s.base.SEED, 11129)
    )
    seed = s.SEEDS[0]
    steps = fit.batches(seed, len(x))[:2]
    records = [
        fit.train(seed, steps, data, appearance, torch.device("cpu"))[1]
        for appearance in (obs, x)
    ]
    left, right = records
    assert left["steps"] == right["steps"] == 2
    assert (
        left["initial"] == right["initial"] and left["generator"] == right["generator"]
    )
    assert left["terminal"] != right["terminal"]


def test_only_full_training_view():
    assert s.selector(s.SEEDS[0], "separation").parent == s.D
    for a in m.ARMS[:-1]:
        assert s.selector(s.SEEDS[0], a).parent != s.D
    with pytest.raises(ValueError):
        s.visual("marks")
    with pytest.raises(ValueError):
        s.selector(0, m.ARMS[0])
    with pytest.raises(ValueError):
        s.path("../held")
