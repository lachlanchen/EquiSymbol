import numpy as np
import pytest
from equisymbol.document_eye import overlap as o
from research.visual_overlap import law, bench


def test_all_actions_and_local_scores():
    v = law.check_small()
    assert v["trials"] == 200 and v["actions"] == 12550
    assert v["max_exact"] < 1e-10 and v["max_compact"] < 1e-10


def test_stable_ties_and_unsupported():
    q = o.select(np.zeros((128, 14)), block=6)
    assert q.cutoff_ties == 127 and q.size_ties == len(o.grid(128))
    assert q.positions.tolist() == [0]
    q = o.maximize(
        6, np.array([2, 3]), lambda k: np.tile([0.1, 0.1, 0, 0, 0.1, 0.9], (len(k), 1))
    )
    assert q.positions.tolist() == [0, 1, 5] and q.cutoff_ties == 1
    for n in (0, 8193):
        with pytest.raises(ValueError):
            o.select(np.zeros((n, 14)))
    with pytest.raises(ValueError):
        o.select(np.full((7, 14), np.nan))
    with pytest.raises(ValueError):
        o.phi([0])
    with pytest.raises(ValueError):
        o.marginal([1.1])


def test_geometry():
    y = bench.mask(
        dict(document=["▁", "前", "本周", "情况"], labels=["O", "O", "B-ans", "E-ans"])
    )
    assert y.tolist() == [False, True, True, True, True]
    mult = law.mixture(y)
    assert mult[1].tolist() == [False, True, True, False, False]
    assert mult[4].all()
    y = np.tile(y, 136)
    a = law.population(law.mixture(y), law.PROB)
    assert len(a["support"]) == 6 and a["n"] == 680
    assert a["storage"]["field"] == 680 * 14 * 8
    assert a["grid"]["regret"] < 0.01
    assert (o.grid(8192)[[0, -1]] == [1, 8192]).all()


def test_correlated_law():
    # Equal marginals can conceal a different relation between membership
    # and mask size. Here conditional moments reflect that relation.
    y = np.asarray([[1, 0, 0, 0], [0, 1, 1, 1]], bool)
    p = np.array([0.5, 0.5])
    np.testing.assert_equal(p @ y, np.full(4, 0.5))
    scores = law.moments(y, p) @ o.phi(1)
    assert scores[0] > scores[1]
    np.testing.assert_allclose(scores[:2], [0.5, 0.25], rtol=0.001)
    assert o.select(law.moments(y, p)).value == pytest.approx(
        law.direct(y, p).value, abs=0.001
    )
