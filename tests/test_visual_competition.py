"""All possible four draws, including tied and unread scores."""

from itertools import product
import math

import pytest

from equisymbol.visual_dialogue import visual_competition as model


def direct(w, values):
    y = [0] * len(w)
    for draw in product(range(len(w)), repeat=4):
        pick = max(draw, key=values.__getitem__)
        y[pick] += math.prod(w[i] for i in draw)
    return tuple(y)


def possible(w, scores, k):
    # All weak orders of missing items, including strict gaps and ties.
    if k == 0:
        levels = range(len(w))
    else:
        seen = sorted(set(scores[:k]))
        levels = list(range(seen[0] - len(w), seen[-1] + len(w) + 1))
    remain = len(w) - k
    answer = None
    for rest in product(levels, repeat=remain):
        a = model.masses(w, scores[:k] + rest)
        if a.count(max(a)) > 1:
            return None
        i = a.index(max(a))
        if answer is not None and i != answer:
            return None
        answer = i
    return answer


def test_all_draws():
    for n in (1, 2, 3, 4):
        for w in ([1] * n, list(range(n, 0, -1)), [11] + [2] * (n - 1)):
            for score in product(range(3), repeat=n):
                ans = model.masses(w, score)
                assert ans == direct(w, score)
                assert ans == model.masses(w, [4 + 2 * x for x in score])


def test_completions():
    for w in ((8, 2, 1), (4, 4, 4), (20, 1, 1), (12, 5, 4), (4, 2, 1), (1,)):
        for k in range(len(w) + 1):
            for terms in product((-4, 0, 4), repeat=k):
                approx = model.certify(w, dict(enumerate(terms)))
                assert approx == possible(w, terms, k)
    with pytest.raises(ValueError):
        model.certify([3, 8], {0: 2.5})


def test_strict_sharpness():
    r = False
    for w in ((34, 5, 2), (3, 2, 1), (10, 9, 4), (8, 2, 1), (5, 3, 2), (5, 4, 1)):
        for x, y in ((0, 1), (1, 0)):
            site = model.certify(w, {0: x, 1: y})
            if site is None or (x, y)[site] == 0:
                continue
            lo, hi = 0, 1
            if x > y:
                lo, hi = 1, 0
            incomplete = model.weight(w[hi], w[lo], w[hi] + w[lo])
            unsafe = model.weight(w[lo], w[2], w[2] + w[lo])
            if incomplete <= unsafe:
                r = True
                assert site == hi and possible(w, (x, y), 2) == site
    assert r


def test_zero_and_near_ties():
    w = model.integers([0.0, -6.0, -7.0])
    first = model.read(w, lambda ids: pytest.fail("Unnecessary read"))
    assert first.index == 0 and first.strict
    with pytest.raises(ValueError):
        first.complete()
    w = model.integers([0.0, 0.0, 0.0])
    result = model.read(w, lambda ids: [3.0] * len(ids), batch=1)
    assert (
        result.complete() == (3.0, 3.0, 3.0) and not result.strict and result.index == 0
    )
    w = model.integers([0.0, -1e-15])
    assert w[0] > w[1] and model.first(model.masses(w, [3.0, 3.0])) == 0
    with pytest.raises(ValueError):
        model.integers([0.0, -1200.0])
    with pytest.raises(ValueError):
        model.masses([0, 3], [1, 2])


def test_adaptive():
    import random

    rng = random.Random(21)
    for n in (3, 8, 9, 96):
        for _ in range(90):
            w = [rng.randrange(1, 1000) for i in range(n)]
            scores = [rng.randrange(10) for i in w]

            def get(ids):
                return [scores[i] for i in ids]

            choice = model.read(w, get, batch=3)
            all_scores = model.read(w, get, batch=3, stop=False)
            assert all_scores.complete() == tuple(scores)
            assert choice.index == all_scores.index
            assert choice.scores == all_scores.scores[: len(choice.order)]
            assert choice.order == all_scores.order[: len(choice.order)]
            assert choice.strict == all_scores.strict
    with pytest.raises(ValueError):
        model.read([1, 1, 1], lambda ids: [1.0, 2.0])
