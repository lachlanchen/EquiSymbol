from __future__ import annotations

import numpy as np
import torch
import pytest
from equisymbol.visual_dialogue import latent_return as m
from research.latent_return import fit, observe


def test_partition_and_local_law():
    t = torch.arange(6400)[None]
    rows = m.chunks(t)[0].numpy()
    assert rows[1, :5].tolist() == [5, 6, 7, 8, 9]
    assert all((m.RAW_TO_GROUP[x] == j).all() for j, x in enumerate(rows))
    torch.manual_seed(1)
    n = 2
    z = torch.randn(n, 6400)
    valid = torch.rand_like(z) > 0.8
    valid[:, :800] = False
    a = torch.randn(n, 6400, 128)
    w = torch.rand(n, 6400, 2) + 0.1
    page = m.field.Page(z, a, a, w, w, valid)
    query = m.field.Observation(z, torch.randn(n, 128), torch.ones(n, dtype=torch.bool))
    data = m.precompute(page, query)
    head = m.Head().eval()
    assert sum(p.numel() for p in head.parameters()) == fit.PARAMS
    d = torch.randn(n, 256, 384)
    assert (head(data.local, data.direction, d) == 0).all()
    baseline = torch.softmax((2 * z).masked_fill(~valid, -torch.inf), dim=1)
    assert torch.allclose(
        data.offset.masked_fill(~data.valid, -torch.inf).softmax(1),
        m.chunks(baseline).sum(2),
        rtol=1e-5,
        atol=1e-7,
    )
    with torch.no_grad():
        head.out[-1].weight.fill_(1.0)
        y = head(data.local, data.direction, d)
        assert torch.equal(
            head(data.local, data.direction, d, rotate=True),
            head(data.local, data.direction, d.flip(1)),
        )
        assert not torch.equal(head(data.local, data.direction, d, rotate=True), y)
        assert torch.equal(
            head(data.local, data.direction, d, no_scene=True),
            head(data.local, data.direction, 0.0 * d),
        )


def test_plateau_and_evidence():
    ids = np.array([0, 1, 7])
    ans = m.choose(ids, np.array([0.0, 1e-25, 0.0]), np.ones(256, dtype=np.float32))
    assert ans == (0, True)
    rng = np.random.default_rng(41)
    for _ in range(45):
        ids = np.flatnonzero(rng.random(6400) < rng.uniform(0.01, 1.0))
        q = rng.integers(-5, 9, len(ids)).astype(np.float64)
        delta = rng.integers(-4, 8, 256).astype(np.float32)
        ix, tie = m.choose(ids, q, delta)
        assert ix == np.argmax(q + delta[m.RAW_TO_GROUP[ids]]) and not tie
    with pytest.raises(ValueError):
        m.representatives(ids[::-1], q)


def test_privileged_loss_and_zeroes():
    q = torch.arange(6400, dtype=torch.float32)[None] * 0.25
    valid = q > 1024
    g = q.softmax(1)
    d = m.chunks(g).sum(2)
    real = observe.privileged(q, valid, d)
    z = m.chunks(valid).any(2)
    assert real.isfinite().all() and real.exp()[~z].sum() == 0
    assert torch.allclose(real.exp().sum(), torch.tensor(1.0), atol=1e-5)
    u = torch.randn_like(d).requires_grad_()
    for name in m.ARMS:
        obj = fit.objective(name, u, d, real, z)
        grad = torch.autograd.grad(obj.sum(), u)[0]
        assert grad.isfinite().all() and not grad[~z].any()
    assert fit.objective("reverse", real, d, real, z).abs().max() < 1e-5
    assert observe.successors([1, 2, 1, 1]).tolist() == [1, 2, 1, 1]
    with pytest.raises(ValueError):
        observe.successors([1, 1])
    assert fit.rate(10, 180) == pytest.approx(0.0015) and fit.rate(
        180, 180
    ) == pytest.approx(0.000075)


def test_geometry_and_real_fit_step():
    y = torch.full((1, 1, 640, 640), 100, dtype=torch.uint8)
    cr = torch.full((1, 2, 160, 160), 128, dtype=torch.uint8)
    photo = m.scene_pixels(y, cr)
    assert photo.shape == (1, 448, 448, 3) and (photo == 100).all()
    n = 2
    data = {
        k: torch.randn(n, *shape).half()
        for k, (dt, shape) in observe.SHAPE.items()
        if dt == "<f2"
    }
    r = torch.randn(n, 256)
    data.update(
        offset=r,
        direct=r.softmax(1),
        real=(2 * r).log_softmax(1),
        other=r.flip(1).log_softmax(1),
        valid=torch.ones_like(r, dtype=torch.bool),
    )
    stats = []
    for name in ("predict", "reverse"):
        raw, meta = fit.train(name, data, torch.from_numpy(fit.order(n)))
        assert meta["steps"] == fit.PASSES
        assert meta["initializer"] != meta["weights"] and len(raw) > 700000
        stats.append(meta)
    assert stats[0]["initializer"] == stats[1]["initializer"]
    assert stats[0]["weights"] != stats[1]["weights"]
