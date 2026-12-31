import numpy as np
import pytest
from equisymbol.decision_radius import relative, boundary


def test_challenger_not_always_second_in_weighted_score():
    # The empty reply has a high price. It can flip the verdict at tiny cost.
    p = np.array([0.6, 0.39, 0.01])
    w = np.array([1.0, 1.0, 30.0])
    r = boundary(p, w)
    assert r.winner == 0 and r.rival == 2
    q = p.copy()
    q[[0, 2]] = r.tied
    assert q[0] == pytest.approx(30 * q[2])
    assert relative(p, q) == pytest.approx(r.nats)


def test_grid_and_attainment():
    rng = np.random.default_rng(23011)
    for n in (2, 3, 7):
        for _ in range(10):
            p = rng.dirichlet(np.ones(n))
            w = np.exp(rng.normal(size=n))
            r = boundary(p, w)
            assert r.nats > 0
            q = p.copy()
            q[[r.winner, r.rival]] = r.tied
            assert relative(p, q) == pytest.approx(r.nats)
            assert abs(q.sum() - 1) < 1e-12
            trials = rng.dirichlet(np.ones(n), size=300)
            drift = (p * (np.log(p) - np.log(trials))).sum(1)
            lost = (w * trials).argmax(1) != r.winner
            assert (drift[lost] >= r.nats - 1e-12).all()


def test_class_merge_preserves_tie_cost_by_proportional_split():
    pooled = boundary([0.6, 0.4], [1.0, 1.0])
    p = np.array([0.2, 0.4, 0.3, 0.1])
    q = np.array([1 / 6, 1 / 3, 3 / 8, 1 / 8])
    assert relative(p, q) == pytest.approx(pooled.nats)
    q[:2] = [0.3, 0.2]
    assert relative(p, q) > pooled.nats


def test_tie_change_script_and_domain():
    p = [0.2, 0.8]
    assert boundary(p, [4, 1], winner=1).nats == 0
    assert boundary(p, [4, 1], winner=0).nats == 0
    assert boundary(p, [6, 1]).winner != boundary(p, [2, 1]).winner
    with pytest.raises(ValueError):
        boundary(p, [1, 1], winner=0)
    for x, w in [
        ([0, 1], [1, 1]),
        ([1], [1]),
        ([0.4, 0.3], [1, 1]),
        (p, [0, 1]),
        (p, [1, np.nan]),
    ]:
        with pytest.raises(ValueError):
            boundary(x, w)
