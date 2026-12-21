import numpy as np
import torch
import pytest

from equisymbol.visual_dialogue import ink_prediction as k


def hierarchy(shuffle=False):
    paths = [
        [10, 11, 0],
        [10, 11, 21, 30, 0],
        [10, 11, 21, 30, 34, 0],
        [10, 0],
        [9, 0],
        [2],
        [3],
    ]
    pos = np.cumsum([0] + list(map(len, paths)))[:-1]
    return k.Hierarchy.from_paths(np.concatenate(paths), pos, 2, shuffle=shuffle)


def test_ends_groups_and_shuffle():
    a, b = hierarchy(), hierarchy(True)
    assert a.singletons.tolist() == [2, 1, 1, 3, 4, 4, 4]
    assert b.order[-2:].tolist() == [5, 6] and not torch.equal(a.order, b.order)
    for g, h in zip(a.groups, b.groups, strict=True):
        assert g.key[b.order].equal(h.key)
        assert g.sizes.equal(h.sizes)
        assert g.sizes.tolist()[-1] >= 1
    assert [g.count for g in a.groups] == [4, 5, 6]
    with pytest.raises(ValueError):
        k.Hierarchy.from_paths(np.array([4, 0, 4]), [0, 2], 1)


@pytest.mark.parametrize("shuffle", [False, True, None])
def test_gradient_and_certificate(shuffle):
    tree = hierarchy(shuffle) if shuffle is not None else None
    gen = torch.Generator().manual_seed(234987)
    z, p = [
        (torch.randn(1024, 7, generator=gen, dtype=torch.double) * 4).requires_grad_()
        for _ in range(2)
    ]
    labels = torch.randint(0, 7, (len(z),), generator=gen)
    info, grad = k.values_and_gradient(z, p, labels, tree)
    val = k.conditional(z, p, labels, tree)
    d = info["ce"]
    if tree is not None:
        d = d + info["levels"].mean(1)
        assert info["levels"].diff(dim=1).min() > -1e-14
        assert torch.all(info["teacher_target"] >= 0.6)
        assert not info["contradicted"].any()
    torch.testing.assert_close(d, val, atol=1e-14, rtol=0)
    val.sum().backward()
    torch.testing.assert_close(grad, z.grad, atol=2e-15, rtol=0)
    assert grad.sum(dim=1).abs().max() < 2e-15 and p.grad is None


def test_bound_at_binary_tie_and_above():
    # Only the complete paths distinguish the two extended actions.
    # They share a prefix of length four. Both stops remain valid alternatives.
    tree = hierarchy()
    x = torch.full((3, 7), -100.0, dtype=torch.double)
    x[:, 1:3] = 0.0
    x[1, 1] = 0.1
    x[2, 1] = -0.1
    t = torch.full_like(x, -100.0)
    t[:, 2] = 0.0
    rows = torch.ones(3, dtype=torch.long)
    info, _ = k.values_and_gradient(x, t, rows, tree)
    assert info["certified"].tolist() == [False, True, False]
    threshold = 1 - np.sqrt(0.5 + np.sqrt(0.6 * 0.4))
    assert abs(info["levels"][0].sum().item() - threshold) < 1e-14
    assert info["levels"][:, :-1].abs().max() < 1e-15


def test_high_confidence_and_refinement():
    v = hierarchy()
    x = torch.eye(7, dtype=torch.double) * 9
    s, _ = k.values_and_gradient(x, x, torch.arange(7), v)
    assert s["certified"].all() and not s["contradicted"].any()
    with pytest.raises(ValueError):
        k.values_and_gradient(x, None, torch.arange(7), v)
