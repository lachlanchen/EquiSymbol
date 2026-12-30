"""Dual bounds, repeated addresses, a proof needing two anchors, and exact ties."""

import numpy as np
import pytest

from research.scientific_reading import alignment as a


def test_unordered_sets():
    fields = np.array([2, 2, 3])
    p = a.pieces(fields)
    assert p.tolist() == [0.25, 0.25, 0.5]
    assert a.goal(np.zeros((3, 48)), fields > 0, fields) is None
    with pytest.raises(ValueError):
        a.weights([])
    teacher = a.goal(np.eye(3), fields > 0, fields)
    assert np.allclose(teacher, p / np.linalg.norm(p))


def test_joint_only():
    h = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 0.0], [0.0, 0.0]])
    b = np.zeros(4)
    fields = np.array([0, 1, 2, 2])
    positive = fields < 2
    t = np.array([1.0, 0.0])
    q = np.array([0.5, 0.8])
    # The two one-sided projections permit the rival, but averaging the
    # two inequalities rules out every query in the same alignment cap.
    assert a.possible(b, h, t, q, fields, positive) == [1, 1, 0]
    assert a.outrank(fields, b, h, positive, q) == 0
    q = np.array([0.0, 0.0])
    assert a.possible(b, h, t, q, fields, positive) == [1, 1, 1]
    assert a.outrank(fields, b, h, positive, q) == 1


def test_local_invariant():
    h = np.eye(4)
    b = np.array([3.0, 0.0, 0.0, 0.0])
    f = np.arange(4)
    assert a.possible(b, h, h[0], h[3], f, f == 0) == [0, 0, 0]


def test_brute_circle():
    grid = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    circle = np.stack([np.sin(grid), np.cos(grid)], axis=1)
    rng = np.random.default_rng(85012)
    for _ in range(64):
        h = rng.normal(size=(9, 2))
        labels = np.arange(9) % 6
        pos = (labels == 2) | (labels == 5)
        b = rng.normal(size=9)
        t, q = circle[rng.integers(len(circle), size=2)]
        lo = a.possible(b, h, t, q, labels, pos)
        subset = circle[(circle @ t) >= q @ t - 1.0e-13]
        scores = subset @ h.T + b
        max_positive = scores[:, pos].max(1)
        allowed = np.max(scores - max_positive[:, None], axis=0) >= 0
        assert len(set(labels[allowed & ~pos])) <= lo[-1]
