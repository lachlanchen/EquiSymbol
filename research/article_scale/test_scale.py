import numpy as np
import pytest
from equisymbol.article_scale import WIDTH, SPAN, windows, geometry, addresses, target, project
from equisymbol.overlap_law import support
from .optimum import Objective


@pytest.mark.parametrize("n,q", [(1, 15), (705, 256), (958, 1), (960, 256), (1513, 30), (4096, 256)])
def test_geometry_and_distribution(n, q):
    cuts = windows(n, q)
    legal = support(n)
    multiplicity = np.zeros_like(legal, dtype=int)
    for i, j in cuts:
        multiplicity[i:j] += support(j - i)
    assert np.array_equal(legal, multiplicity > 0)
    assert multiplicity.max() <= 2
    assert legal.sum() == addresses(n)
    for (i, j), a in zip(cuts, geometry(cuts)):
        assert (1 / multiplicity[i:j][support(j - i)]).sum() == a
    y = np.zeros((len(cuts), WIDTH))
    v = np.zeros(WIDTH)
    scores = [np.full((j - i, SPAN), k * 10000.0) for k, (i, j) in enumerate(cuts)]
    p, gate = project(scores, y, n, q, v)
    for m in ["zero", "learned"]:
        assert abs(np.exp(gate[m]).sum() - 1) < 1e-14
        assert np.max(np.abs(p.distribution(m) - legal / legal.sum())) < 1e-14
        assert abs(np.exp(p.fields[m]).sum() - 1) < 1e-14
    assert target(cuts, [(0, 1)]).sum() == 1
    if len(cuts) > 1:
        start = cuts[1][0]
        t = target(cuts, [(0, 1), (start, start + 1), (start, start + 1)])
        assert list(t[:2]) == [0.75, 0.25]
        x = cuts[0][1]
        assert target(cuts, [(x - 1, x + 1)])[1] == 1.0


def test_conditional_measures():
    n, q = 1910, 19
    cuts = windows(n, q)
    rng = np.random.default_rng(73)
    x = rng.normal(size=(len(cuts), WIDTH))
    v = rng.normal(size=WIDTH) / 50
    scores = [rng.normal(size=(j - i, SPAN)) for i, j in cuts]
    p, g = project(scores, x, n, q, v)
    other, gg = project([y + k * 500 for k, y in enumerate(scores)], x + 6, n, q, v)
    for m in ("zero", "learned"):
        assert np.max(np.abs(other.distribution(m) - p.distribution(m))) < 1e-14
        assert np.max(np.abs(gg[m] - g[m])) < 1e-12
        assert abs(np.exp(p.fields[m]).sum() - 1) < 1e-14


def test_objective():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(5, 17))
    v = rng.normal(size=17)
    args = [np.array([0, 3]), np.log([85, 7, 97, 24, 13]), np.array([0.5, 0.25, 0.25, 1.0, 0.0])]
    objective = Objective(x, *args)
    value, grad = objective(v)
    delta = 1e-5 * np.eye(17)
    observed = np.array([(objective(v + d)[0] - objective(v - d)[0]) / 2e-5 for d in delta])
    np.testing.assert_allclose(observed, grad, atol=1e-9)
    shifted = Objective(x + np.arange(17)[None, :], *args)
    assert abs(shifted(v)[0] - value) < 1e-12
    np.testing.assert_allclose(grad, shifted(v)[1], atol=1e-12)


def test_residual_with_heterogeneous_gate_sizes():
    rng = np.random.default_rng(114)
    x = rng.normal(size=(9, 11))
    obj = Objective(
        x,
        np.array([0, 2, 5]),
        np.log([3, 2, 9, 3, 8, 7, 5, 7, 7]),
        np.array([0.7, 0.3, 1, 0, 0, 0, 0.5, 0.5, 0]),
    )
    for _ in range(10):
        v, u = rng.normal(size=(2, 11))
        cost, g = obj(v)
        alt, _ = obj(u)
        assert cost <= alt + 50 * (g @ g) + 1e-13
        assert alt >= cost + g @ (u - v) + 0.005 * ((u - v) @ (u - v)) - 1e-13
