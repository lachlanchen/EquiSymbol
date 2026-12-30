"""Exact point enumeration compared with the piecewise stability test."""

import numpy as np
import pytest
from research.turn_memory import stability as st


def pretend(w, k, n):
    p = np.minimum(np.arange(n + st.COUNT), n - 1)
    b = np.searchsorted(st.BREAK, np.arange(n)[None, :] - p[:, None], side="right")
    m = np.exp(k[np.arange(len(p))[:, None], b])
    return w[:, None] + np.log(m / m.mean(1)[:, None])


@pytest.mark.parametrize("size", [1, 2, 5, 16, 27, 33, 65, 133, 519])
def test_exact_obstructions_and_variation(size):
    rng = np.random.default_rng(42)
    p = rng.uniform(0.1, 1.0, size)
    p /= p.sum()
    for _ in range(4):
        w = rng.normal(size=size + st.COUNT)
        k = rng.uniform(-4, 4, (len(w), 14))
        k[size:] = 0
        m = pretend(w, k, size)
        at = np.log(np.exp(m) @ p)
        i = at.argmax()
        t = st.evaluate(w, k, p, at, i)
        delta = m[i] - m
        delta[i] = np.inf
        assert t["min_log_gap"] == pytest.approx(delta.min())
        assert delta[t["worst"], t["position"]] == pytest.approx(delta.min())
        if delta.min() > 1e-8:
            assert t["category"] == "invariant" and t["variation"] == 1
        else:
            assert t["category"] == "sensitive" and t["variation"] < 1
        for j in range(min(20, size)):
            mask = p * (1 - 0.99 * t["variation"])
            mask[j] += 0.99 * t["variation"]
            assert (np.exp(m) @ mask).argmax() == i


def test_known_neutral_and_ties():
    n = 151
    p = np.ones(n) / n
    w = np.zeros(n + st.COUNT)
    k = np.zeros((len(w), 14))
    # At mark 5 the negative band [-32,-16) lies entirely off the page.
    k[5, 5] = 0.9
    assert st.evaluate(w, k, p, w, 0)["category"] == "border"
    k[5, 7] = 0.9
    r = st.evaluate(w, k, p, w, 0)
    assert r["variation"] == 0 and r["category"] == "sensitive"
    k[:] = 0
    r = st.evaluate(w, k, p, w, 0)
    assert r["variation"] == 0 and r["category"] == "border"
    with pytest.raises(AssertionError):
        st.evaluate(w, k, p, w, 1)


def test_interior_region_affects_nonuniform_but_not_uniform_attention():
    n = 130
    p = np.ones(n) / n
    w = np.zeros(n + st.COUNT)
    w[-1] = 0.2
    k = np.zeros((len(w), 14))
    k[50, 8] = 2.0
    table = pretend(w, k, n)
    assert np.max(abs(np.log(np.exp(table) @ p) - w)) < 1e-13
    r = st.evaluate(w, k, p, w, len(w) - 1)
    assert (
        r["worst"] == 50 and r["category"] == "sensitive" and 66 <= r["position"] < 82
    )
    assert abs(r["variation"] - (np.exp(0.2) - 1) / (np.ptp(np.exp(table[50])))) < 1e-7
