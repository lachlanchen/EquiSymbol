import numpy as np
import pytest
import torch
from research.ink_prediction import rivals as z
from equisymbol.visual_dialogue import ink_prediction as k


def tree():
    return k.Hierarchy.from_paths(
        np.array([10, 11, 0, 10, 12, 0, 8, 0, 2, 3]), np.array([0, 3, 6, 8, 9]), 2
    )


def test_distinct_max_without_majority_and_tie_attainment():
    r = torch.tensor([[0.6, 0.2, 0.2, 0, 0]], dtype=torch.float64)
    q = torch.tensor([[0.49, 0.255, 0.255, 0, 0]], dtype=torch.float64)
    ok = z.tests(q, r, torch.tensor([0]), tree())[0]
    assert not ok[0] and not ok[4] and ok[1] and ok[2] and ok[7]
    point = r.sqrt().clone()
    point[0, :2] = point[0, :2].mean()
    u = point.norm()
    tied = (point / u).square()
    a = (r.sqrt() * tied.sqrt()).sum()
    assert torch.allclose(a, u)
    assert a.item() == pytest.approx((1 - (0.6**0.5 - 0.2**0.5) ** 2 / 2) ** 0.5)
    assert not z.tests(tied, r, torch.tensor([0]), tree()).any()


def test_numerical_modes_and_boundary():
    gen = torch.Generator().manual_seed(235)
    p, q = [
        (3 * torch.randn(5000, 5, generator=gen, dtype=torch.float64)) for _ in range(2)
    ]
    labels = torch.randint(0, 5, (len(p),), generator=gen)
    hierarchy = tree()
    r = p.softmax(1) * 0.4
    r[torch.arange(len(labels)), labels] += 0.6
    bits = z.tests(q.softmax(1), r, labels, hierarchy)
    compare = k.values_and_gradient(q, p, labels, hierarchy)[0]
    assert torch.equal(bits[:, 0], compare["certified"])
    assert torch.equal(bits[:, 5], compare["correct"])
    assert bits[:, 6].any() and bits[:, 8].any()
    assert not torch.any(bits[:, 0] & ~bits[:, 1])
    assert not torch.any(bits[:, 2] & ~bits[:, 5])


def test_non_linear_counts_on_answers():
    b = np.array([[0, 1, 1, 1, 0, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0]], dtype=bool)
    rows = z.assertions_per_response(b, [(3, 5)])
    assert rows[0]["whole"] == [0, 1, 1, 1, 0, 1, 1, 1, 0]
    assert z.summary(rows)["counts"]["mode"] == 2
    with pytest.raises(ValueError):
        z.assertions_per_response(b, [(4,)])
    assert len(set(z.chosen())) == 16 and [v // 128 for v in z.chosen()] == list(
        range(16)
    )
