"""Enumerate every reading, including the all-background path, up to eight sites."""

import itertools
from pathlib import Path
import json
import numpy as np
import pytest
from equisymbol.document_eye import bonds as d
from research.reading_bonds import quadrature


def joint(law):
    spots = np.array(list(itertools.product((0, 1), repeat=len(law.p))))
    y = spots[:, 0]
    probs = np.where(y, law.p[0], 1 - law.p[0])
    for i, r in enumerate(law.r):
        a = law.p[i]
        b = law.p[i + 1]
        pair = np.array([[1 - max(a, b), max(0, b - a)], [max(0, a - b), min(a, b)]])
        comb = (1 - r) * np.outer([1 - a, a], [1 - b, b]) + r * pair
        probs *= comb[spots[:, i], spots[:, i + 1]] / np.where(spots[:, i], a, 1 - a)
    return probs, spots


def test_all_small_choices_are_covered():
    rng = np.random.default_rng(6212)
    for n in range(1, 9):
        for mode in range(5):
            p = rng.uniform(0.001, 0.999, n)
            r = rng.uniform(0, d.CAP, n - 1)
            if mode == 1:
                r.fill(0)
            if mode == 2:
                r.fill(d.CAP)
            if mode == 3:
                p.fill(0.5)
                r.fill(0)
            if mode == 4:
                p[::2] = d.EPS
                p[1::2] = 1 - d.EPS
            law = d.Law(p, r)
            mass, t = joint(law)
            assert mass.sum() == pytest.approx(1.0, abs=1e-13)
            assert (t.T @ mass) == pytest.approx(p, abs=2e-11)
            terms = np.array([law.log_terms(row).sum() for row in t])
            assert np.exp(terms) == pytest.approx(mass, abs=2e-14)
            chosen = np.isin(np.arange(n), law.mode())
            assert np.exp(law.log_terms(chosen).sum()) == pytest.approx(
                max(mass), abs=2e-14
            )
            x, w = d.points()
            y = t.sum(1)
            moments = t.T @ (mass[:, None] * x[None, :] ** (y[:, None] - 1))
            assert law.moments() == pytest.approx(moments, abs=2e-13)
            address = t[1:]
            approx = np.sum((address @ moments) * 2 * w * x ** y[1:, None], axis=1)
            exact = (2 * (address @ t.T) / (y[1:, None] + y[None, :])) @ mass
            assert np.all(abs(approx - exact) <= 1e-12 + d.ERROR * exact)
            got = law.choose()
            where = np.flatnonzero(
                (address == np.isin(np.arange(n), got.sites)).all(1)
            )[0]
            assert got.reward == pytest.approx(max(approx), abs=2e-13)
            assert approx[where] == pytest.approx(got.reward, abs=2e-13)
            assert exact[where] >= (1 - d.ERROR) / (1 + d.ERROR) * max(exact) - 1e-13
            assert got.pruned + len(set(got.tested)) == n


def test_full_and_branch_search_agree_on_hard_pages():
    rng = np.random.default_rng(9494)
    for n in (93, 129, 507, 2045):
        p = rng.beta(0.13, 1.4, n).clip(d.EPS, 1 - d.EPS)
        r = rng.uniform(0, d.CAP, n - 1)
        m = d.Law(p, r).moments()
        x, w = d.points()
        action = d.maximize(m)
        best = -1.0
        for i in range(1, n + 1):
            s = (2 * w * x**i) @ m.T
            rank = np.argsort(-s, kind="stable")[:i]
            value = s[rank].sum()
            if value > best:
                best = value
                chosen = np.sort(rank)
        assert action.reward == pytest.approx(best, abs=2e-12)
        assert action.pruned > n // 2 and action.closest > 1e-10
        assert (chosen == action.sites).all()


def test_shortest_and_earliest_ties():
    vals = np.zeros((40, 42))
    assert d.maximize(vals).sites.tolist() == [0]
    assert d.Law([0.5] * 6, [0] * 5).mode().tolist() == []
    assert d.Law([0.02] * 9, [0.5] * 8).mode().tolist() == []
    assert len(d.Law([0.02] * 9, [0.5] * 8).choose().sites) > 0


def test_integral_receipt():
    record = json.loads(
        Path("evidence/stream-v1/reading-bonds/quadrature.json").read_bytes()
    )
    assert quadrature.verify() == record
    assert record["denominators"] == 2 * d.LIMIT and record["upper_ppm"] == 62


def test_all_lengths_and_corners():
    p = np.array([d.EPS, 1 - d.EPS] * 4096)
    raw = d.Law(p, np.full(len(p) - 1, d.CAP))
    assert np.array_equal(raw.choose().sites, np.arange(1, len(p), 2))
    assert np.array_equal(raw.mode(), np.arange(1, len(p), 2))


def test_large_site_changes_can_follow_a_common_draw():
    n = 30
    marginals = np.r_[np.full(5, 0.97), np.full(n - 5, 0.32)]
    hard = d.Law(marginals, [d.CAP] * (n - 1))
    soft = d.Law(marginals, [0.0] * (n - 1))
    assert np.array_equal(hard.p, soft.p)
    assert (
        hard.log_terms(np.ones(n, bool)).sum()
        > soft.log_terms(np.ones(n, bool)).sum() + 20
    )
    assert not np.array_equal(hard.choose().sites, soft.choose().sites)


@pytest.mark.parametrize(
    "p,r",
    [
        ([], []),
        ([1.0], []),
        ([0.3, 0.9], []),
        ([0.9], [True]),
        ([0.8, 0.2], [1.0]),
        ([np.inf], []),
        ([0.8], [np.nan]),
    ],
)
def test_refuse_invalid_pages(p, r):
    with pytest.raises(ValueError):
        d.Law(p, r)
