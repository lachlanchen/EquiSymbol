"""Exact reduction on two candidates. Non-equivalence with three."""

from fractions import Fraction as Q
from io import BytesIO
import numpy as np
import torch
import pytest

from research.ink_in_context import geometry as g, fit, replicate, compare
from equisymbol.visual_dialogue.visual_quote import Head


def loss(x, p, k):
    return (sum(a * b for a, b in zip(x, p, strict=True)) - x[k]) ** 2


def test_quadratic_reduction_and_genuine_break():
    for b in range(11):
        for y in range(2):
            p = [Q(b, 10), Q(10 - b, 10)]
            x = [Q(-7), Q(3)]
            assert (
                loss(x, p, y)
                == loss(x[::-1], p, y)
                == 50 * sum((z - (i == y)) ** 2 for i, z in enumerate(p))
            )
    assert loss([-1, 0, 1], [Q(1, 2), Q(0), Q(1, 2)], 1) == 0
    assert loss([0, 1, -1], [Q(1, 2), Q(0), Q(1, 2)], 1) > 0


def test_rotate_and_scale():
    g0 = torch.Generator().manual_seed(5)
    size = [2, 3, 4]
    x = torch.randn(3, 4, 11, generator=g0)
    valid = torch.arange(4) < torch.tensor(size)[:, None]
    x[~valid] = 0
    y = torch.tensor([[1, 0], [2, 1], [2, 3]])
    idx = g.rotation_index([dict(spans=list(range(n)), key=str(n)) for n in size], size)
    for n, m in zip(size, idx.tolist(), strict=True):
        assert sorted(m) == list(range(4)) and all(m[t] != t for t in range(n))
    scale, rot, report = g.audit(x, valid, idx, y)
    assert report["by_number"]["2"]["changed"] == 0
    assert report["by_number"]["4"]["changed"] == 1
    assert torch.equal(x[0, 0], rot[0, 1])
    for j, s in enumerate(size):
        expected = torch.pdist(x[j, :s]).square().mean() / 22
        torch.testing.assert_close(scale[j], expected)


def test_matching_brier_gradient_in_all_directions():
    torch.manual_seed(258)
    x = torch.randn(3, 4, 12)
    y = torch.tensor([[0, 1], [1, 0], [1, 0]])
    q = torch.randn(3, 2, 12)
    k = torch.randn(3, 2, 4, 12)
    mode = Head(width=12, features=6)
    z = (torch.arange(4) < 2)[None].expand(3, -1)
    x[:, 2:] = 0
    common = q, k, z, y
    _, scale = g.distances(x, z)
    vals = []
    gradients = []
    for arm, last in (
        ("predict", x),
        ("rotate", x[:, [1, 0, 2, 3]]),
        ("scale", scale.float()),
    ):
        c, _ = fit.objective(mode, (*common, last), arm)
        vals.append(c)
        gradients.append(torch.autograd.grad(c, mode.parameters()))
    for i in [1, 2]:
        torch.testing.assert_close(vals[0], vals[i])
        for u, v in zip(gradients[0], gradients[i], strict=True):
            torch.testing.assert_close(u, v, rtol=5e-4, atol=5e-6)
    t = torch.eye(4, 12).unsqueeze(0).expand(3, -1, -1) * np.sqrt(12)
    z = ~torch.zeros_like(z)
    a, _ = fit.objective(mode, (q, k, z, y, None), "equi")
    b, _ = fit.objective(mode, (q, k, z, y, t), "predict")
    torch.testing.assert_close(a, b)


def test_binding_saved_question_and_slots():
    a = np.arange(4 * 2048, dtype="<f4")
    f = BytesIO(a.tobytes())
    header = dict(offset=0, digest=g.c.digest(f.getvalue()))
    q, k = replicate.inputs(f, header, 3, "cpu")
    assert q.shape == (1, 1, 2048) and k.shape == (1, 3, 2048)
    assert k[0, 0, 0] == 2048 and k[0, 2, -1] == 8191
    with pytest.raises(ValueError):
        replicate.inputs(f, header, 3, "cpu")
    with pytest.raises(ValueError):
        replicate.inputs(BytesIO(a.tobytes()), header, 2, "cpu")
    assert replicate.inputs(f, None, 0, "cpu") == (None, None)


def test_one_article_and_paired_orders_are_the_units():
    data = []
    for face in ("serif", "sans"):
        x = {
            k: [int((k == "equi" or face == "serif") and i != 0) for i in range(5)]
            for k in g.MODES
        }
        data.append(
            dict(
                key="a",
                source="two",
                style=face,
                hits=x,
                correct={k: [4 * v for v in r] for k, r in x.items()},
            )
        )
    summary = compare.summarize(data)
    assert summary["articles"] == 1
    v = summary["comparisons"]
    assert len(v) == 10 and v["equi-vs-place"]["bounds"] == pytest.approx([0.4, 0.4])
    assert v["equi-vs-predict"]["low"] == 0 and v["scale-vs-equi"]["high"] == 0
    parts = {k: summary for k in ("two-en", "two-zh", "four-en", "four-zh")}
    assert not compare.gates(parts)["equi"]
    summary["articles"] = 40
    assert compare.gates(parts) == dict(equi=True, scale=False, within=False)
    v["equi-vs-predict"]["bounds"][0] = -0.05
    assert not compare.gates(parts)["equi"]
