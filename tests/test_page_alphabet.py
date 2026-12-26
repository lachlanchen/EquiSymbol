import math
import numpy as np
import pytest
import torch

from equisymbol.visual_dialogue import inline as m, page_alphabet as p


@pytest.mark.parametrize("n", range(1, 10))
def test_geometry(n):
    rng = np.random.default_rng(n)
    d, x = rng.normal(size=(2, n, 24))
    u = p.base(d, n)
    z, deg = p.combine(u, x)
    t, other = p.combine(u, x, shift=True)
    assert not deg and not other
    for q in (u, z, t):
        np.testing.assert_allclose(q @ q.T, np.eye(n) - 1 / n, atol=1e-12)
        np.testing.assert_allclose(q.sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(z @ u.T, (np.eye(n) - 1 / n) / math.sqrt(2), atol=1e-12)
    if n > 1:
        assert not np.allclose(t, z)
        np.testing.assert_allclose(((z - t) ** 2).sum(-1), 1, atol=1e-12)
        assert p.combine(u, np.zeros_like(u))[1]
        assert p.combine(u, u)[1]
    perm = rng.permutation(n)
    np.testing.assert_allclose(z[perm], p.combine(u[perm], x[perm])[0], atol=1e-12)


def test_area():
    w = p.weights((12, 8), [(2, 0, 9, 4), (3, 2, 12, 8)], (1, 4, 4))
    np.testing.assert_allclose(w, [[2 / 3, 1 / 3, 0, 0], [1 / 6, 1 / 6, 1 / 3, 1 / 3]])
    f = torch.arange(8).float().reshape(8, 1)
    np.testing.assert_allclose(p.Geometry(1, w).read(f), [[4 / 3], [1 + 4 / 3 + 0.5]])
    with pytest.raises(ValueError):
        p.weights((12, 8), [(0, 1, 13, 5)], (1, 4, 4))


def fake():
    return m.Ports(tuple(range(9)), tuple(range(9, 18)), tuple(range(9, 22)))


def test_conditional_mass_and_gradients():
    ids = fake()
    gen = torch.Generator().manual_seed(4096)
    raw = torch.randn((4, m.surface.SIZE), generator=gen, requires_grad=True)
    sizes = torch.tensor([1, 2, 3, 9])
    b = torch.randn((4, 9), generator=gen, requires_grad=True)
    s = torch.tensor([11.0, -99.0, -0.8, 1.0], requires_grad=True)
    z = p.redistribute(raw, s, sizes, b, ids)
    t = m.scores(raw, s, sizes, "split", ids)
    mask = torch.ones(t.shape[-1], dtype=torch.bool)
    mask[list(ids.pictures)] = False
    assert torch.equal(z[:, mask], t[:, mask])
    torch.testing.assert_close(z[:, ~mask].logsumexp(-1), t[:, ~mask].logsumexp(-1))
    torch.testing.assert_close(z.logsumexp(-1), t.logsumexp(-1))
    assert z[0, ids.pictures[1:]].isneginf().all()
    loss = -z.log_softmax(-1)[torch.arange(4), torch.tensor([9, 10, 11, 2])].sum()
    loss.backward()
    for x in raw, s, b:
        assert torch.isfinite(x.grad).all()
    assert b.grad[2].abs().sum() > 0.01
    assert b.grad[1, 2:].eq(0).all()
    assert b.grad[3].abs().sum() < 1e-5


def test_causal_feedback():
    ids = fake()
    x = torch.ones(2, 5, 32)
    y = torch.tensor([[9, 0, 8, 10, 1], [8, 1, 5, 6, 17]])
    z = torch.eye(32)[:9].expand(2, -1, -1)
    f = p.enter(x, y, z, ids)
    mask = y < 9
    assert torch.equal(x[mask], f[mask])
    assert torch.equal(
        f,
        torch.cat(
            [p.enter(x[:, j : j + 1], y[:, j : j + 1], z, ids) for j in range(5)], 1
        ),
    )
    assert f[0, 0, 0] == 1 + math.sqrt(2)
    assert f[1, -1, 8] == 1 + math.sqrt(2)
    assert x.eq(1).all()
