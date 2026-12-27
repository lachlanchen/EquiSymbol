"""Executable checks of host search, ties and image rendering."""

from itertools import product
from math import inf

import numpy as np
from PIL import Image
import pytest

from equisymbol import rapid_reading as r, late_cuts
from equisymbol.ink_span import interval


def naive(x, cap):
    candidates = [
        (float(x[i, 0]) + float(x[j, 1]), -i, -(j + 1))
        for i in range(len(x))
        for j in range(i, min(i + cap, len(x)))
    ]
    ranked = sorted(candidates, reverse=True)
    score, s, e = ranked[0]
    return -s, -e, score, (ranked[1][0] if len(ranked) > 1 else -inf)


def test_small_ties():
    for n in range(1, 5):
        for values in product((-2, 0), repeat=2 * n):
            data = np.asarray(values, np.float32).reshape(n, 2)
            for cap in range(1, n + 2):
                assert r.top2(data, cap) == naive(data, cap)


def test_wide_intervals_and_rounded_earliest():
    rng = np.random.default_rng(417)
    for n in (1, 2, 23, 127, 128, 129, 255, 384, 512):
        for cap in (1, 7, 128):
            for data in (rng.normal(size=(n, 2)), rng.integers(-7, 7, size=(n, 2))):
                data = data.astype(np.float32)
                z = r.top2(data, cap)
                assert z == naive(data, cap)
                assert z[:3] == interval.interval(*data.T, cap=cap)
    assert r.top2([[2**75, 0], [0, 2]]) == (0, 1, 2**75, 2**75)


def test_ends_in_different_windows_and_overlaps():
    a = np.zeros((212, 2), np.float32)
    b = np.zeros_like(a)
    a[140, 0] = 4
    a[160, 1] = 3
    b[25, 0] = 4
    b[60, 1] = 3
    assert r.two_windows([(0, a), (100, b)]) == ((125, 161, 7.0), 0)
    assert r.two_windows([(0, a), (115, b)]) == ((140, 161, 7.0), 0)
    b[60, 1] = 2.75
    assert r.two_windows([(0, a), (100, b)]) == ((140, 161, 7.0), 0.25)


def test_fields():
    g = np.random.default_rng(222)
    for n in (0, 1, 12, 123, 8192):
        for a in (g.normal(size=(n, 5)), g.integers(-2, 2, size=(n, 5))):
            z = a.astype(np.float32)
            assert r.fields(z) == interval.partition(z)


def test_many_rectangles():
    g = np.random.default_rng(114)
    for width in (1, 4, 29, 256, 512, 16384):
        for rows in (1, 2, 8):
            for sparse in (True, False):
                img = g.integers(0, 256, size=(rows, 32, width), dtype=np.uint8)
                if sparse:
                    img[img < 253] = 0
                    img[:, 13, width // 2] = 33
                sites = np.asarray(
                    [
                        (j, x, g.integers(1, 65))
                        for j in range(rows)
                        for x in sorted(g.choice(width, min(53, width), replace=False))
                    ]
                )
                assert r.rectangles(img, sites) == late_cuts.boxes(img, sites)


def test_bad_shapes():
    raw = np.ones((2, 32, 8), np.uint8)
    for inp in [np.zeros((0, 2)), np.zeros((513, 2)), np.zeros((2, 3)), [[inf, 2]]]:
        with pytest.raises(ValueError):
            r.top2(inp)
    for bad in (0, -1, 129, 2**40 + 2):
        with pytest.raises(ValueError):
            r.top2([[1, 1]], bad)
    for sites in (
        [[0, 0, 1], [0, 0, 1]],
        [[0, 0, 0]],
        [[0, 8, 1]],
        [[-1, 2, 3]],
        [[0, 0]],
    ):
        with pytest.raises(ValueError):
            r.rectangles(raw, sites)
    with pytest.raises(ValueError):
        r.rectangles(raw[:, :31], [[0, 3, 1]])
    with pytest.raises(ValueError):
        r.fields([[1, 1, 1, 1, np.nan]])


def test_tape_identity():
    src = Image.fromarray(
        np.random.default_rng(7).integers(0, 256, (32, 160), dtype=np.uint8)
    )
    marks = [[k, 0, k + 8, 32] for k in range(0, 160, 8)]
    for bounds in (None, (3, 4, 2.0), (0, 16, 1.0)):
        inp = src, marks[:16], marks[16:], (0, 0, 16, 16, 20, 20), bounds
        assert r.render(*inp) == late_cuts.draw(*inp)


def test_full_range_and_tight_tie():
    a = np.array([[8.0, 9.0], [8.0, 8.75]], np.float32)
    b = a.copy()
    b[1, 1] = 9.0
    assert r.discrepancy([(0, a)], [(0, b)]) == r.two_windows([(0, a)])[1] == 0.25
    assert r.two_windows([(0, b)])[1] == 0.0
    assert r.discrepancy([(0, a)], [(0, a + [42, -6])]) == 0
    assert r.discrepancy([(0, a), (2, b)], [(0, a + 1), (2, b + 3)]) == 4
    assert r.threshold([0, 0.125]) == 0.125
    assert r.threshold([0.126]) == 0.25
    with pytest.raises(ValueError):
        r.threshold([inf])


def test_fallback(monkeypatch):
    net = object.__new__(r.Recheck)
    net.limit = 0.25
    net.calibrate = False
    a = np.array([[8.0, 9.0], [8.0, 8.75]], np.float32)
    b = a.copy()
    b[1, 1] = 10.0
    monkeypatch.setattr(r, "enqueue", lambda *args: [(0, b)])
    monkeypatch.setattr(r, "copied", lambda z: z)
    for x, route, result in (
        (a, "close", (0, 2, 18.0)),
        (b, "first", (0, 2, 18.0)),
        (b * np.nan, "nonfinite", (0, 2, 18.0)),
    ):
        if route == "first":
            x[1, 0] = 7
        assert net._finish(None, None, None, [(0, x)]) == result
        assert net.trace["route"] == route


def test_aggregate_case_low_quality_and_read_disagreement():
    from research.rapid_reading.check import summarise
    from research.rapid_reading.study import ARM

    be = dict(boundary=[dict(boards=[dict(uuid="device")])] * 2, joules=100.0)
    big = dict(hot=be)
    questions = [
        dict(
            corpus="novels" if j < 64 else "exams",
            i=j // 4,
            j=j // 2 % 2,
            face=j % 2,
            source=str(j),
        )
        for j in range(128)
    ]
    prior = [dict(plane=True, plane_s=2.0) for q in questions]
    flags = {
        (q["corpus"], q["i"], q["j"], q["face"], q["source"]): dict(
            whole=True, plane=True
        )
        for q in questions
    }
    records = {
        key: {k: dict(same=n) for k in ARM}
        for key, n in (("times.gz", 384), ("checks.gz", 3300))
    }
    ledger = dict(
        meters={k: [be] * 3 for k in ARM},
        elapsed={
            k: [128 * x * rate for x in (2.0, 1.0, 3.0)]
            for k, rate in zip(ARM, (0.02, 0.01, 0.005))
        },
    )
    times = {
        (k, i): [clock / 128] * 128
        for k, slots in ledger["elapsed"].items()
        for i, clock in enumerate(slots)
    }

    def run(passed):
        return summarise(
            "whole", ledger, records, times, big, prior, flags, questions, passed
        )["recheck"]

    assert run(True)["qualified_100"]
    assert not run(False)["qualified_100"]
    next(iter(flags.values()))["whole"] = False
    assert not run(True)["qualified_100"]
    assert run(True)["optional"]
    records["checks.gz"]["recheck"]["same"] -= 1
    assert not run(True)["optional"] and not run(True)["accuracy"]
