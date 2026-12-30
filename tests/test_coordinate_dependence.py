from itertools import product
from math import log2, prod

import numpy as np
import torch
from research.coordinate_dependence.mass import bits, budgets, compare


def test_two_opposing_circulations_attain_the_constants():
    for change in ([[1, -1], [-1, 1]], [[1, 0, -1], [0, -1, 1], [-1, 1, 0]]):
        n = len(change)
        d = torch.tensor(change, dtype=torch.double)
        p = (2 - d) / (2 * n * n)
        q = p.sum(0, keepdim=True) * p.sum(1, keepdim=True)
        delta = q - p
        cost, error = budgets(p, q)
        assert error.max() < 1e-14
        if n == 2:
            assert torch.allclose(cost, 4 * delta[0, 0])
            assert torch.allclose(cost, 2 * (delta[0, 0] - delta[0, 1]))
        else:
            assert torch.allclose(cost, 3 * (delta[0, 0] - delta[1, 1]))


def test_joint_projection_can_change_the_winner():
    p = torch.tensor([[[0.32, 0.33], [0.31, 0.04]]], dtype=torch.double)
    pre, err, first, second = compare(torch.tensor([[0.0, 10.0]]), p.log())
    assert first.argmax().item() != second.argmax().item()
    assert not pre["certificate"].item()
    assert err.max() < 1e-13


def test_direct_comparison_and_coverage():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(8123)
    shapes = (31, 20)
    outside = torch.randn(*shapes, 6, generator=rng)
    outside[:, :, 5] += 2.2
    view = torch.randn(*shapes, 6, 4, generator=rng) * 2.1
    report, error, first, second = compare(outside, view)
    x = first.exp().numpy()
    y = second.exp().numpy()
    assert report["certificate"].sum() > report["control"].sum()
    assert report["control"].sum() > report["gate"].sum()
    assert error.max() < 1e-12
    assert np.allclose(x.sum(-1), 1) and np.allclose(y.sum(-1), 1)
    for j, (p, q) in enumerate(zip(x.reshape(-1, 29), y.reshape(-1, 29), strict=True)):
        g = 5
        a = int(p.argmax())
        l1 = np.abs(p - q).sum()

        def change(k):
            if k == a or (k < g and a < g):
                return None
            if min(k, a) < g:
                return 4
            return (
                2 if (a - g) // 4 == (k - g) // 4 or (a - g) % 4 == (k - g) % 4 else 3
            )

        proof = (a < g and p[a] >= p[g:].sum()) or all(
            p[a] - p[b] > l1 / change(b) + 1e-10 for b in range(29) if change(b)
        )
        assert proof == bool(report["certificate"].flatten()[j])
        if proof:
            assert a == q.argmax()


def test_full_path_enumeration_including_repeated_characters():
    scores = torch.randn(
        2, 5, 4, generator=torch.Generator().manual_seed(99), dtype=torch.float64
    ).log_softmax(-1)
    truth = np.array([[3, 3, 1], [1, 2, 1]], dtype=np.int64)
    got, drift = bits(scores, truth)
    for i in range(2):
        p = scores[i].exp().numpy()
        mass = 0
        for seq in product(range(4), repeat=5):
            if [
                a for k, a in enumerate(seq) if a and (k == 0 or seq[k - 1] != a)
            ] == list(truth[i]):
                mass += prod(p[k, a] for k, a in enumerate(seq))
        assert abs(got[i] + log2(mass)) < 1e-12
    assert drift.max() < 1e-12
