"""Independent dense calculations include repeats, absent symbols, ties and zeros."""

from itertools import product
import numpy as np
import pytest
import torch
from equisymbol import visual_grid as grid, paired_type as net
from research.paired_type import loss


def calculations(arm, dtype=torch.float64):
    rng = torch.Generator().manual_seed(5)
    law = net.Refinement(arm, 5).to(dtype)
    with torch.no_grad():
        for p in law.parameters():
            p.copy_(torch.randn(p.shape, generator=rng, dtype=dtype))
    h = torch.randn(4, 13, 5, generator=rng, dtype=dtype, requires_grad=True)
    x = torch.randn(4, 13, grid.EXT + 1, generator=rng, dtype=dtype, requires_grad=True)
    p = net.normalized(x)
    full = torch.cat([p[..., : grid.EXT], p[..., grid.EXT :] + law.dense(h)], -1)
    labels = np.array(
        [
            [3, 96, 96, 4, 0, 0],
            [2, 8, 8, 0, 0, 0],
            [3, 178, 51, 178, 0, 0],
            [5, grid.SIZE - 1, 12, 96, 47, 1234],
        ],
        dtype="i4",
    )
    y = loss.encode(labels, h.device)
    d = loss.ctc(full, y.full, y.length)
    sparse = loss.nll(p, h, law, y)
    params = (x, h, *law.parameters())
    expected = torch.autograd.grad(d.sum(), params, retain_graph=True)
    found = torch.autograd.grad(sparse.sum(), params)
    return {
        "value": float((d - sparse).abs().max().detach()),
        "grad": max(
            float((u - v).abs().max()) for u, v in zip(expected, found, strict=True)
        ),
    }


@pytest.mark.parametrize("arm", ["pair", "table"])
def test_exact(arm):
    error = calculations(arm)
    assert max(error.values()) < 2.0e-10
    assert max(calculations(arm, torch.float32).values()) < 1.0e-3


def test_mixed_ties():
    rng = torch.Generator().manual_seed(3027)
    for arm in ("table", "pair"):
        head = net.Refinement(arm, 7)
        h = torch.randn(3, 5, 7, generator=rng)
        x = torch.randn(3, 5, grid.EXT + 1, generator=rng)
        for delta in (-6.0, 8.0, 14.0):
            p = x.clone()
            p[..., grid.EXT] += delta
            p = net.normalized(p)
            scores, keys = net.joint_choice(p, h, head)
            full = torch.cat(
                [p[..., : grid.EXT], p[..., grid.EXT :] + head.dense(h)], -1
            )
            a, b = full.max(-1)
            assert torch.equal(b, keys)
            assert torch.allclose(scores, a, atol=1.0e-6)
        # Exact equality between a short path and all grid items goes to the first.
        with torch.no_grad():
            for item in head.parameters():
                item.zero_()
            p = torch.full_like(x, -100.0)
            p[..., grid.EXT] = 0.0
            p[..., 0] = head.dense(h)[..., 0]
            assert net.joint_choice(p, h, head)[1].eq(0).all()
            p[..., 0] -= 1
            assert net.joint_choice(p, h, head)[1].eq(grid.EXT).all()


def test_rounding_order():
    class Fixed:
        arm = "pair"

        @staticmethod
        def axes(h):
            r = torch.full((len(h), 128), -90.0)
            c = torch.full((len(h), 64), -90.0)
            r[:, 0] = -1.0e-7
            r[:, 1] = 0
            c[:, 0] = -10.0
            return r, c

    p = torch.full((1, 1, grid.EXT + 1), -50.0)
    p[..., grid.EXT] = 0.0
    assert net.joint_choice(p, torch.zeros(1, 1, 1), Fixed())[1].item() == grid.EXT


def test_all_target_paths():
    y = loss.encode(np.array([[2, 2, 2, 0], [3, 2, 1, 2]]), "cpu")
    q = torch.tensor(
        [
            [0.13, 0.21, 0.52, 0.14],
            [0.04, 0.29, 0.03, 0.64],
            [0.3, 0.1, 0.2, 0.4],
            [0.6, 0.1, 0.1, 0.2],
        ],
        dtype=torch.float64,
    )
    x = q.log().unsqueeze(0).expand(2, -1, -1)
    small = x.gather(-1, y.slots.clamp_min(0)[:, None, :].expand(-1, 4, -1))
    result = loss.expand(small, y.slots)
    assert (result.exp().sum(-1) - 1).abs().max() < 1.0e-15
    logs = loss.ctc(result, y.order, y.length) - 4 * np.log(2.0)

    def collapse(path):
        return tuple(
            j for i, j in enumerate(path) if j > 0 and (not i or path[i - 1] != j)
        )

    for i, label in enumerate(((2, 2), (2, 1, 2))):
        direct = sum(
            float(q[range(4), list(a)].prod())
            for a in product(range(4), repeat=4)
            if collapse(a) == label
        )
        assert abs(np.log(direct) + float(logs[i])) < 1.0e-13


@pytest.mark.parametrize(
    "bad", [[1, 1, 1], [0, 0, 0], [2, 1, 0], [2, 1, grid.SIZE], [2, -1, 2]]
)
def test_no_bad_paths(bad):
    with pytest.raises(ValueError):
        loss.encode(np.asarray([bad]), "cpu")
