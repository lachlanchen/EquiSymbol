import itertools
from dataclasses import replace
from random import Random

import pytest
from equisymbol.visual_dialogue.fallible_writing import (
    Channels,
    LEVELS,
    alternative,
    compose,
)
from research.fallible_writing.envelope import Span, envelope, verify, solve


def brute(f, d, k):
    scores = [a * (d - k) + b * k for a, b in zip(f.clue, f.unrelated)]
    return scores.index(max(scores))


def check(bank, d):
    counts = [0] * (d + 1)
    for f, y in bank:
        cells = envelope(f, d)
        verify(f, cells, d)
        winners = [c.site for c in cells for _ in range(c.first, c.last + 1)]
        assert winners == [brute(f, d, k) for k in range(d + 1)]
        for j, w in enumerate(winners):
            counts[j] += y[w]
    report = solve(bank, d)
    assert (report["k"], report["hits"]) == (counts.index(max(counts)), max(counts))
    assert report["optimal_values"] == counts.count(max(counts))


def test_exhaustive_small():
    for d in (1, 2, 3, 4, 7):
        bank = []
        for t in itertools.product(range(1, 4), repeat=6):
            bank.append((Channels(t[:3], t[3:]), [t[0] % 2, t[4] % 2, t[5] % 2]))
        check(bank, d)


def test_large_numbers():
    rng = Random(1200460)
    for d in (13, 64, 127):
        bank = []
        for n in range(1, 35):

            def draw():
                return tuple(rng.randint(1, 1 << 193) for _ in range(n))

            f = Channels(draw(), draw())
            y = [rng.randrange(2) for _ in range(n)]
            bank.extend(((f, y), (f.constant(), y)))
        check(bank, d)


def test_one_point_winner():
    f = Channels((2, 3, 1), (2, 1, 3))
    m = LEVELS // 2
    assert envelope(f) == [Span(0, m - 1, 1), Span(m, m, 0), Span(m + 1, LEVELS, 2)]
    assert solve([(f, [1, 0, 0])])["k"] == m
    bad = envelope(f)
    bad[1] = replace(bad[1], site=1)
    with pytest.raises(ValueError):
        verify(f, bad)
    with pytest.raises(ValueError):
        verify(f, bad[:1])


def test_pooled_word_can_outweigh_individually_stronger_branches():
    f = Channels((4, 5), (4, 5))
    reads = [dict(end=True, text="Ｎ"), dict(end=True, text="R")]
    # Scores at half are 8 vs 7.5. The first site pools two agreeing readings.
    assert compose(f, LEVELS // 2, "N", True, reads) == (0, False)
    assert f.locate(LEVELS // 2) == 1
    assert compose(f, LEVELS // 2, "N", False, reads) == (1, False)
    assert compose(f, LEVELS, "N", True, reads) == (1, True)
    assert compose(f, LEVELS, "N", True, None) == (1, False)
    assert not alternative("A", True, dict(end=False, text="B"))
    assert not alternative("A", True, dict(end=True, text="  "))


def test_fallibility():
    a = Channels.observe([0.0, -1.0], [0.0, 0.5])
    b = Channels.observe([0.0, -1.0], [0.5, 1.0])
    assert a.locate(0) == b.locate(0) == 1
    assert a.locate(LEVELS) == b.locate(LEVELS) == 0
    assert a.locate(LEVELS // 8) == 0
    assert b.locate(LEVELS // 8) == 1
    assert a.trust(LEVELS // 8) < b.trust(LEVELS // 8)
    for x in (a, b):
        assert x.constant().trust(LEVELS // 8) == 0.875
    assert Channels.observe([2, 1], [0, 0]).locate(LEVELS // 2) == 0


def test_bad_fields():
    for x, y in (
        ([], []),
        ([1], []),
        ([1], [float("nan")]),
        ([float("inf")], [1]),
        ([0, -800], [0, 0]),
    ):
        with pytest.raises(ValueError):
            Channels.observe(x, y)
    with pytest.raises(ValueError):
        Channels((1,), (2,)).locate(-1)
    with pytest.raises(ValueError):
        solve([])
