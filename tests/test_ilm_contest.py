"""Anonymous competing-site tests. No corpus access."""

from itertools import combinations, permutations
import numpy as np
import pytest
from research.compile_ilm_contest import render, separate, outside, white_runs, core


def test_roles_keep_question_order_and_unknown_names():
    p = list(range(1, 13))
    t = [(8, 2), (2, 3)]
    d = [(0, 1), (6, 1)]
    a, b, n, m = render(p, t, d, [101, 102, 103, 104])
    assert a == [103, 2, 102, 6, 104, 8, 101, 11, 12] and b == [101, 2, 104, 6, 102, 8, 103, 11, 12]
    assert n == (6, 1) and m == (2, 1)
    assert np.array_equal(
        core.positions(np.asarray([2, 3] + a), 2), core.positions(np.asarray([2, 3] + b), 2)
    )
    x, y, n, m = render(p, t, [], [101, 102])
    assert x[n[0]] == y[m[0]] == 101 and x[m[0]] == y[n[0]] == 102


def test_exhaustive_order():
    p = [1, 2, 1, 3, 4, 2, 5]
    sites = [(i, n) for i in range(7) for n in range(1, 8 - i)]
    for group in combinations(sites, 4):
        if all(separate(u, v) for u, v in combinations(group, 2)):
            for j in permutations(group):
                a, b, i, m = render(p, j[:2], j[2:], [6, 7, 8, 9])
                for k, where in enumerate([i, m]):
                    assert where[0] == j[k][0] - sum(n - 1 for s, n in j if s < j[k][0])
                    assert a[where[0]] == k + 6 and b[where[0]] == k + 8
                assert len(a) == len(b) == len(p) - sum(n - 1 for _, n in group)
                assert [g for g in a if g <= 5] == [g for g in b if g <= 5]


def test_draws_and_empty_fallbacks():
    rng = np.random.default_rng(365)
    p = [3, 0, 9, 10, 0, 8, 1, 0, 4, 0, 7, 5]
    targets = [(0, 1), (8, 1)]
    assert list(white_runs(p, {0})) == [(0, 1), (2, 2), (5, 2), (8, 1), (10, 2)]
    selected, tag = outside(0, [9, 10], [8], p, targets, {0}, rng)
    assert tag == "novel" and set(selected) == {(5, 2), (10, 2)}
    selected, tag = outside(1, p, p, p, targets, {0}, rng)
    assert tag == "shared" and all(n == 1 for _, n in selected)
    selected, tag = outside(0, [], [], [1, 2, 3, 4], [(0, 1), (3, 1)], {0}, rng)
    assert tag == "cells" and set(selected) == {(1, 1), (2, 1)}
    with pytest.raises(ValueError):
        outside(1, [], [], [1, 0, 0, 4], [(0, 1), (3, 1)], {0}, rng)


@pytest.mark.parametrize(
    "t,d,ids",
    [
        ([(2, 1), (1, 2)], [], [10, 11]),
        ([(0, 1), (1, 1)], [(1, 1), (3, 1)], [10, 11, 12, 13]),
        ([(0, 1), (1, 1)], [], [10, 10]),
        ([(0, 1), (1, 1)], [], [2, 10]),
        ([(0, 1), (4, 1)], [], [7, 9]),
        ([(0, 1), (2, 1)], [(3, 1)], [6, 7, 8]),
    ],
)
def test_reject(t, d, ids):
    with pytest.raises(ValueError):
        render([1, 2, 3, 4], t, d, ids)


def test_real_workbench():
    from PIL import Image
    from equisymbol import Folio, Glyph
    from equisymbol.competition import challenge
    from equisymbol.exchange import exchange

    def pic(k):
        return Glyph.from_image(Image.new("RGBA", (k + 3, 12), (0, k, 44, 101)))

    f = Folio(tuple(pic(k) for k in range(10)))
    q = [Folio((pic(0),)), Folio((pic(4),))]
    m = [pic(j) for j in range(12, 16)]
    model = exchange()
    trial = challenge(model, f, q, [(6, 9), (1, 2)], m, distractors=[(4, 5), (9, 10)])
    a, b = trial.pairs
    assert a.first.answers == a.other.answers == ((6, 7),)
    assert b.first.answers == b.other.answers == ((1, 2),)
    assert a.first.source.cells[6] == m[0] and a.other.source.cells[6] == m[2]
    assert a.first.source == b.first.source
    results = trial.evaluate(model)
    assert len(results) == 4 and all(v.stop == "edge" for v, _ in results)
    for site in ([(1, 2), (1, 3)], [(1, 3)], [(0, 11), (2, 4)]):
        with pytest.raises(ValueError):
            challenge(model, f, q, site, m[:2])
    with pytest.raises(ValueError):
        challenge(model, f, q, [(6, 9), (1, 2)], [m[0], pic(4)])
    inverse = challenge(model, f, q, [(6, 9), (1, 2)], m[:2])
    assert inverse.pairs[0].other.source.cells[6] == m[1]


@pytest.mark.parametrize("used", [True, False])
def test_effect_needs_question(used):
    from research.grade_ilm_contest import summarize

    def claim(correct):
        return dict(
            exact=correct,
            start=correct,
            width=True,
            includes=correct,
            marginal=correct,
            single=correct,
            left_fixed=correct,
            right_fixed=correct,
            left=0,
            right=1,
        )

    rows = []
    for i in range(24):
        for t in range(18):
            blank = t >= 10
            rows.append(
                dict(
                    group=i,
                    cluster=i // 2,
                    slot=t % 2,
                    mode="original" if t < 2 else "four",
                    blank=blank,
                    scores={
                        "two": claim(False),
                        "worst": claim(False),
                        "four": claim(not used or not blank),
                    },
                )
            )
    result = summarize(rows, 41)
    assert result["articles"] == 24 and result["clusters"] == 12
    assert result["eligible"] == used
    assert result["paired"]["adjusted"]["lower"] == int(used)
    assert result["paired"]["pictures"]["lower"] == 1
    assert not summarize(rows[:18], 41)["qualified"]
