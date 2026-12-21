import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from PIL import Image
from equisymbol.visual_dialogue import print_location as m, print_learning as l
from equisymbol.visual_dialogue import (
    regional_evidence as e,
    regional_learning as learn,
)


def test_spread_gradient():
    torch.manual_seed(0)
    x = torch.rand(3, 7, 4, dtype=torch.float64, requires_grad=True)
    z = torch.rand(3, 7, dtype=torch.float64, requires_grad=True)
    p = z.softmax(-1)
    exact = (
        (p[:, :, None, None] * p[:, None, :, None]) * (x[:, :, None] - x[:, None]).abs()
    ).sum((1, 2)) * 0.5
    fast = l.spread(p, x)
    torch.testing.assert_close(exact, fast)
    first = torch.autograd.grad(exact.sum(), (x, z), retain_graph=True)
    second = torch.autograd.grad(fast.sum(), (x, z))
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b)


def test_boundary_ties():
    a = np.array([[0.0, 0.0, 0.25, 0.3], [0.35, 0.4, 0.6, 0.9]])
    assert np.array_equal(m.median(np.array([0.5, 0.5]), a), a[0])
    assert np.array_equal(m.median(np.array([0.5 - 1e-14, 0.5 + 1e-14]), a), a[1])
    assert m.enclose(a[0], (12, 11)) == [0, 0, 3, 4]
    with pytest.raises(ValueError):
        m.enclose([0.0, 0.0, 0.0, 0.0], (4, 4))
    with pytest.raises(ValueError):
        m.median([1.0, -0.2], a)


def test_cdf_identity_and_bound():
    rng = np.random.default_rng(4600)
    cases = 0
    for k in range(120):
        hw = (3, 7)
        logits = rng.normal(size=(21, 5)) * 3.0
        decision = m.locate(logits, hw, [210, 90])
        p, a, med = decision.probabilities, decision.proposals, decision.fractions
        assert np.array_equal(m.exact_median(p, a), med)
        y = a[k % 21]
        lengths = np.abs(a - y)
        dispersion = 0.5 * np.einsum("i,j,ijk->k", p, p, np.abs(a[:, None] - a[None]))
        score = p @ lengths - dispersion
        for i in range(4):
            grid = np.unique(np.r_[a[:, i], 0, 1])
            f = (a[:, i, None] <= grid[None, :-1]).T @ p
            oracle = ((f - (y[i] <= grid[:-1])) ** 2) @ np.diff(grid)
            assert np.isclose(score[i], oracle, atol=1e-12)
            assert abs(med[i] - y[i]) <= 4 * score[i] + 1e-12
        s = np.maximum(
            np.minimum(med[2:], y[2:]) - np.maximum(med[:2], y[:2]), 0
        ).prod()
        iou = s / ((med[2:] - med[:2]).prod() + (y[2:] - y[:2]).prod() - s)
        bound = 4 * np.sum((score[:2] + score[2:]) / (y[2:] - y[:2]))
        assert 1 - iou <= bound + 1e-12
        cases += 1
    assert cases == 120


def test_physical_coordinates_and_padding():
    raw = np.random.default_rng(590).normal(size=(12, 5))
    p, a = m.edges(raw, (3, 4))
    b = torch.tensor(np.pad(raw, ((0, 6), (0, 0))))[None]
    pos = torch.tensor(np.pad(e.r.position((3, 4)).reshape(-1, 5), ((0, 6), (0, 0))))[
        None
    ]
    valid = (torch.arange(18) < 12)[None, :, None]
    _, q, loc = l.project(b, pos, valid, torch.tensor([[4.0, 3.0]]))
    assert np.allclose(q[0, :12], p) and not q[0, 12:].any()
    np.testing.assert_allclose(a, loc[0, :12].numpy())
    source = np.arange(12 * 9 * 3, dtype="uint8").reshape(9, 12, 3)
    box = m.locate(raw, (3, 4), [12, 9]).box
    x, y, u, v = box
    assert np.array_equal(m.crop(Image.fromarray(source), box), source[y:v, x:u])


def test_matched_updates(tmp_path):
    g = np.random.default_rng(322)
    rows = [
        dict(size=[16, 18], grid=[3, 4], box=b)
        for b in ([2, 3, 6, 9], [13, 15, 15, 17])
    ]
    examples = [
        (
            g.normal(size=(2, 12, 1152)).astype(np.float16),
            g.integers(0, 24, (3, 4)) / 24,
        )
        for _ in rows
    ]
    dev = torch.device("cpu")
    d = learn.Data.collect(rows, examples, dev, {})
    task = l.labels(rows, dev)
    assert task[2].tolist() == [5, 11]
    same = []
    for mode in (*m.RULES, "patch"):
        net, log = l.train(d, task, mode, None, epochs=1)
        same.append((log["initial"], log["order"]))
        f = tmp_path / (mode + ".safetensors")
        save_file(net.state_dict(), f)
        if mode != "patch":
            v = e.prepare(examples[0][0], (3, 4))
            assert np.array_equal(m.raw(net, v, (3, 4)), m.raw(m.load(f), v, (3, 4)))
    assert same[0] == same[1] and same[2][1] == same[1][1]
