"""Independent reconstruction and full-shape tests for the narrow encoder."""

import torch
from torch import nn
from torch.nn.functional import linear
import pytest

from equisymbol.phrase_reader import Field
from equisymbol.normalized_reader import HEADS, INNER, WIDTH
from equisymbol.evidence_reader import EvidenceReader
from research.normalized_reading import project as p, calibrate as c


@pytest.mark.parametrize("width,count", [(3, 2), (1, 5)])
def test_equations(width, count):
    torch.manual_seed(4)
    layer = nn.Linear(12, 9).double()
    norm = nn.LayerNorm(9, eps=1e-10).double()
    x = torch.randn(3, 11, 12, dtype=torch.float64)
    x[:, :, 2] = x[:, :, 0] + x[:, :, 1]
    z = layer(x) + torch.randn(3, 11, 9, dtype=torch.float64)
    valid = torch.arange(11)[None, :] < torch.tensor([[5], [10], [9]])
    measure = p.Moments(12, "cpu")
    with torch.no_grad():
        for i in range(3):
            measure.add(x[i : i + 1], z[i : i + 1], norm.eps, valid[i : i + 1])
        m, cov = measure.covariance()
        k, maps, r = p.solve(layer.weight, layer.bias, m, cov, width, count)
        a = x[valid]
        weights = 1 / (z[valid].var(-1, unbiased=False) + norm.eps)
        weights /= weights.sum()
        expected = weights @ a
        torch.testing.assert_close(m, expected)
        torch.testing.assert_close(cov, ((a - expected).T * weights) @ (a - expected))
        direct = []
        for i in range(0, 12, width):
            s = slice(i, i + width)
            contribution = linear((a - expected)[:, s], layer.weight[:, s])
            direct.append(float(weights @ p.centered(contribution).square().sum(-1)))
        expected_groups = sorted(sorted(range(12 // width), key=lambda i: -direct[i])[:count])
        assert r["retained"] == expected_groups
        approx = []
        for tag, (w, b) in maps.items():
            item = nn.Linear(len(k), 9).double()
            item.weight.copy_(w)
            item.bias.copy_(b)
            approx.append(item)
            actual = layer(a) - item(a[:, k])
            torch.testing.assert_close(weights @ actual, torch.zeros(9, dtype=weights.dtype))
            assert float(weights @ p.centered(actual).square().sum(-1)) == pytest.approx(
                r[tag + "_error"]
            )
        e = p.post_error(layer, norm, x, z, valid, k, approx).reshape(2, 3)
        for target, (loss, bound, fail) in zip(approx, e, strict=True):
            before = norm(z[valid])
            after = norm(z[valid] - layer(a) + target(a[:, k]))
            torch.testing.assert_close(loss, (after - before).square().sum())
            assert fail == 0 and loss < bound
        # Independent ridge solution in sample space.
        features = (a - m) * weights[:, None].sqrt()
        target = p.centered(layer(a) - approx[0](a[:, k])) * weights[:, None].sqrt()
        u = features[:, k]
        delta = u.T @ torch.linalg.solve(u @ u.T + r["ridge"] * torch.eye(len(a), dtype=u.dtype), target)
        torch.testing.assert_close(delta.T, maps["project"][0] - maps["mean"][0])
        assert r["mean_error"] > r["project_error"] + r["penalty"]


def test_normalization_and_ties():
    eye = torch.eye(8, dtype=torch.float64)
    w = eye.clone()
    w[:, :4] += 32
    k, maps, r = p.solve(w, torch.zeros(8), torch.ones(8, dtype=w.dtype), eye, 2, 2)
    assert k.tolist() == [0, 1, 2, 3]
    assert r["retained"] == [0, 1]
    torch.testing.assert_close(maps["mean"], maps["project"])
    with pytest.raises(ValueError):
        p.solve(w, torch.zeros(8), torch.ones(8), eye, 3, 1)


@torch.no_grad()
def test_all_blocks():
    torch.manual_seed(1)
    full = EvidenceReader(32768, 12).eval()
    full.book.codes.zero_()
    candidates = c.starts(full, "cpu")
    inputs = Field(
        torch.tensor([[0, 12, 17, 2, 10, 1]]),
        torch.tensor([[1, 1, 2, 2, 4, 4]]),
        torch.randn(1, 6, 384),
        torch.ones(1, 6, 18),
        torch.tensor([[4, 2]]),
    )
    observe = p.Local(full)
    full(inputs)
    idx = {}
    try:
        for name, layer, norm in p.branches(full):
            a, z = observe.activations[name]
            assert a.shape[:2] == z.shape[:2] == (1, 6)
            n = layer.in_features
            config = (WIDTH, HEADS) if name.endswith("out") else (1, INNER)
            k, maps, r = p.solve(
                layer.weight,
                layer.bias,
                torch.zeros(n, dtype=torch.double),
                torch.eye(n, dtype=torch.double),
                *config,
            )
            p.transplant(full, candidates, name, k, maps)
            idx[name] = k
            if name.endswith("out"):
                rows = candidates["project"].get_submodule(name.replace("out", "qkv"))
                orig = full.get_submodule(name.replace("out", "qkv"))
                t = torch.randn(3, 384)
                torch.testing.assert_close(rows(t).view(3, 3, -1), orig(t).view(3, 3, -1)[:, :, k])
        verify = c.replay([(inputs, torch.tensor([[0]]), 0)], full, observe, candidates, idx, [0])
        assert len(verify["local"]) == 24
        assert verify["phrases"] == 5
        assert verify["models"]["mean"] == verify["models"]["project"]
    finally:
        observe.close()
    net = candidates["project"]
    assert not observe.activations and net.inventory()["floating"] == 11698148
    assert full.inventory()["floating"] - net.inventory()["floating"] == 10041600
    assert not net.extra and len(net.layers) == 12
    with pytest.raises(ValueError):
        net(inputs, blend=1)
