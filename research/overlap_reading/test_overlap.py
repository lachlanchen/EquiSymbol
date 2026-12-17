"""The fitted reader is unnecessary for the projection identities."""

import numpy as np
import pytest
from equisymbol.overlap_law import windows, support, reconcile, SEAM, SPAN


def normal(x):
    y = np.exp(x - x.max())
    return y / y.sum()


def dense(cuts, n, source):
    total = np.zeros((n, SPAN))
    h = np.zeros_like(total)
    for (i, j), x in zip(cuts, source, strict=True):
        a = support(j - i)
        total[i:j][a] += x[a]
        h[i:j][a] += 1
    return total, h


@pytest.mark.parametrize("n,q", ((1, 1), (704, 256), (705, 256), (960, 1), (1727, 1), (4096, 256)))
def test_cover_and_seams(n, q):
    cuts = windows(n, q)
    assert cuts[0][0] == 0 and cuts[-1][-1] == n
    assert all(j - i <= 960 - q for i, j in cuts)
    assert all(a[1] - b[0] == SEAM for a, b in zip(cuts, cuts[1:]))
    _, count = dense(cuts, n, [np.zeros((j - i, SPAN)) for i, j in cuts])
    assert np.array_equal(count >= 1, support(n)) and count.max() <= 2
    assert np.count_nonzero(count == 2) == (len(cuts) - 1) * support(SEAM).sum()


@pytest.mark.parametrize("n,q", ((61, 80), (961, 256), (1513, 37), (3278, 225)))
def test_shift_and_calibration(n, q):
    rng = np.random.default_rng(n)
    logits = rng.normal(size=(n, SPAN))
    logits[~support(n)] = -np.inf
    truth = normal(logits)
    cuts = windows(n, q)
    local = [logits[a:b].copy() for a, b in cuts]
    for (a, b), x in zip(cuts, local):
        x[~support(b - a)] = np.nan
    shifted = [x + c for x, c in zip(local, rng.uniform(-900, 900, len(local)))]
    combined = reconcile(shifted, n, q)
    assert np.allclose(truth, combined.distribution("overlap"), rtol=1e-12, atol=0)
    assert combined.top("overlap")[:2] == reconcile(local, n, q).top("overlap")[:2]
    for name in combined.fields:
        assert abs(combined.distribution(name).sum() - 1) < 1e-12
        if name != "raw":
            assert np.allclose(
                combined.distribution(name),
                reconcile(local, n, q, methods=(name,)).distribution(name),
                rtol=1e-12,
                atol=0,
            )
        one = reconcile(shifted, n, q, methods=(name,))
        assert one.top(name) == combined.top(name)


def test_kl_gradient_and_controls():
    # Each logit derivative of the convex objective is a sum of the fitted
    # conditional probabilities minus the observed local probabilities.
    n, q = 2201, 87
    rng = np.random.default_rng(812)
    cuts = windows(n, q)
    local = [rng.standard_normal((j - i, SPAN)) * 1.25 for i, j in cuts]
    for (i, j), a in zip(cuts, local):
        a[~support(j - i)] = -np.inf
    p = [normal(a) for a in local]
    result = reconcile(local, n, q)
    exact = result.distribution("overlap")
    conditional = []
    for i, j in cuts:
        u = exact[i:j].copy()
        u[~support(j - i)] = 0
        conditional.append(u / u.sum())
    grad, _ = dense(cuts, n, [x - z for x, z in zip(conditional, p)])
    assert np.abs(grad).max() < 1e-14
    assert not np.allclose(exact, result.distribution("local"), rtol=1e-8, atol=0)
    for name, raw in zip(("raw", "local"), ([np.exp(a) for a in local], p)):
        sums, count = dense(cuts, n, raw)
        expected = sums / count.clip(min=1)
        expected /= expected.sum()
        assert np.allclose(result.distribution(name), expected, atol=0, rtol=1e-13)


def test_winner_seam_and_same_start():
    n, q = 2103, 34
    cuts = windows(n, q)
    x = np.zeros((n, SPAN))
    start = cuts[-1][0]
    x[start, [17, 73]] = 102
    x[start + 3, 0] = 102
    local = [x[i:j].copy() for i, j in cuts]
    run = reconcile(local, n, q)
    assert run.top("first")[:2] == (0, 1)
    assert run.top("overlap")[:2] == run.top("local")[:2] == run.top("raw")[:2] == (start, start + 18)
    local[0][0, 0] = -np.inf
    with pytest.raises(ArithmeticError):
        reconcile(local, n, q)
    for bad in ((0, 43), (302, 0), (631, 257)):
        with pytest.raises(ValueError):
            windows(*bad)


def test_disagreement_on_rare_event():
    # Counting the two windows as equally reliable within the seam is wrong.
    n, q = 1149, 36
    cuts = windows(n, q)
    a, b = [np.full((j - i, SPAN), -11200.0) for i, j in cuts]
    a[0, 0] = 0
    b[-1, 0] = -35
    a[-SEAM, 0] = 0
    a[-SEAM, 1] = -1
    b[0, 0] = -90
    b[0, 1] = -60
    fitted = reconcile([a, b], n, q)
    i = cuts[1][0]
    dist = fitted.distribution("overlap")
    assert dist[i, 0] / dist[i, 1] > 2.71
    assert np.isfinite(fitted.fields["overlap"][support(n)]).all()
