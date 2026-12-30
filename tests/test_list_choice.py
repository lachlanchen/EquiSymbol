import math
import itertools
from collections import defaultdict

import numpy as np
import pytest

from equisymbol import list_choice as ls, set_reading as original


def slow(keys, band):
    entries = defaultdict(list)
    for i, row in enumerate(band):
        for j, r in enumerate(row, 1):
            if r > 0:
                entries[tuple(keys[i : i + j])].append((i, r))
    ranks = []
    for term, x in entries.items():
        i, m = max(x, key=lambda ir: ir[1])
        ranks.append(
            original.Part(
                i, i + len(term), math.fsum(y for _, y in x), float(m), len(x)
            )
        )
    return sorted(ranks, key=lambda t: (-t.mass, t.start, t.end))


def exhaustive(ranks):
    d = len(ranks)
    ps = [v.chance for v in ranks]
    exact = {}
    results = []
    for truth in itertools.product((False, True), repeat=d):
        exact[truth] = math.prod(p if b else 1 - p for b, p in zip(truth, ps))
    for k in range(d + 1):
        results.append(
            math.fsum(
                pr * (2 * sum(truth[:k]) / (k + sum(truth)) if k + sum(truth) else 1)
                for truth, pr in exact.items()
            )
        )
    return results, [exact[tuple(j < i for j in range(d))] for i in range(d + 1)]


def test_exhaustive():
    rng = np.random.default_rng(902)
    for d in range(1, 11):
        for _ in range(10):
            b = np.exp(rng.uniform(-6, 2, size=(d, 1)))
            r = ls.select(list(range(d)), b)
            scores, prob = exhaustive(slow(list(range(d)), b))
            assert np.allclose(scores[: len(r.utility)], r.utility, rtol=0, atol=2e-13)
            assert r.sizes["parts"] == np.argmax(scores)
            assert r.sizes["mode"] == np.argmax(prob)
            assert r.sizes["required"] == np.argmax(scores[1:]) + 1
            for mode, n in r.sizes.items():
                assert abs(math.exp(r.log_exact[mode]) - prob[n]) < 2e-14
            if len(r.utility) <= d:
                assert max(scores[len(r.utility) :]) <= r.pruned_bound + 1e-13
                assert r.pruned_bound < r.lower


def test_repeated_and_nested():
    rng = np.random.default_rng(881)
    for length in [1, 2, 3, 4, 8, 11, 25, 96]:
        for n in [1, 3, 8, 21, 72, 140]:
            for alphabet in (1, 3, n + 1):
                keys = rng.integers(0, alphabet, n).tolist()
                a = rng.choice(
                    [0.0, 0.02, 1e-20, 0.1, 0.2, 0.2, 0.5, 0.7], size=(n, length)
                )
                a[np.arange(n)[:, None] + np.arange(length) >= n] = 0.0
                a[0, 0] = 0.125
                ref = slow(keys, a)
                x = ls.Groups(keys, a)
                assert len(ref) == len(x.mass)
                assert ref == sorted(
                    (x.witness(j) for j in range(len(x.mass))),
                    key=lambda t: (-t.mass, t.start, t.end),
                )
                if len(x.mass) < 900:
                    decision = ls.select(keys, a)
                    assert (
                        decision.picks("mode")
                        == original.choose(keys, a, exhaustive=True).pooled
                    )
                    assert decision.ranking == tuple(ref[: len(decision.ranking)])


def test_joint_parts_beat_no_response():
    a = np.array([[0.64], [0.64], [0.64]])
    z = ls.select("abc", a)
    assert z.sizes == dict(mode=0, parts=3, existence=3, required=3)
    assert z.utility[3] > z.utility[0]
    # The event of a nonempty reference need not justify a diffuse answer.
    y = ls.select("abcdefghij", np.full((10, 1), 0.08))
    assert y.sizes == dict(mode=0, parts=0, existence=10, required=10)
    assert y.utility[0] < 0.5


def test_physical_alias_and_strict_tie():
    z = ls.select("aca", np.array([[0.48, 0.6], [0.0, 0.17], [0.48, 0]]))
    a = z.ranking[0]
    assert (a.start, a.end, a.mass, a.places) == (0, 1, 0.96, 2)
    v = ls.select("a", [[math.log(2)]])
    assert v.sizes == dict(mode=0, parts=0, existence=0, required=1)
    assert v.utility[0] == pytest.approx(v.utility[1])
    y = ls.select("a", [[1e4]])
    assert y.sizes["parts"] == 1
    assert y.log_exact["parts"] == 0


def test_workspace():
    for bad in [[], [[0.0]], [[math.nan]], [[math.inf]], [[-1.0]], [[0.4, 0.1]]]:
        with pytest.raises(ValueError):
            ls.select("a", bad)
    with pytest.raises(ls.BudgetExceeded):
        ls.select("a" * 4097, np.full((4097, 1), 0.01))
    with pytest.raises(ls.BudgetExceeded):
        ls.select(list(range(4096)), np.full((4096, 1), 2.0))


def test_log_product():
    rng = np.random.default_rng(881)
    p = np.concatenate(
        ([1.0, 0.999999, 0.125, 0.125], np.exp(rng.uniform(-35, -6, 90000)))
    )
    x, w = ls._rule(103)
    c = ls._product(p, x)
    assert np.allclose(
        c, [np.exp(np.log1p(-(1 - y) * p).sum()) for y in x], rtol=3e-13, atol=1e-17
    )


def test_unreachable_uncertainty():
    a = np.zeros((1024, 96))
    a[33, 1] = 700
    a[922, 7] = 0.2
    a[80, 80] = 1e-31
    x = ls.select("ab" * 512, a)
    assert x.sizes["parts"] == 1
    assert x.ranking[0].start == 33
    assert x.ranking[0].places == 1
    assert x.mean < 2
