"""Symmetric feature records, forced ties and a physical example at each width."""

from collections import Counter
from itertools import combinations
from math import log

import numpy as np
import pytest

from research.reading_across_pages import separation as s


def test_signed_channels():
    results = s.cycles()
    assert sum(d["cases"] for d in results) == 104
    assert min(d["least_margin"] for d in results) > 0.99999


def test_orbits_and_direction():
    query = np.array([0], np.uint16)
    pages = [(np.array([i], np.uint16), np.array([(i + 1) % 6], np.uint16)) for i in range(6)]
    x = s.runs.rows(query, pages)
    for linked in (False, True):
        # Independent comparison of complete ordered inputs and their reversals.
        def record(i, j):
            base = np.stack((x[i, 0], x[j, 0], x[i, 1 + j] if linked else np.zeros_like(x[i, 0])))
            return base.tobytes()

        order = [frozenset([record(i, j), record(j, i)]) for i, j in combinations(range(6), 2)]
        ids = s.ids(x, 6, linked)
        assert all((order[i] == order[j]) == (ids[i] == ids[j]) for i, j in combinations(range(15), 2))
    assert s.ids(x, 6, False).count(s.ids(x, 6, False)[0]) == 4
    assert s.ids(x, 6, True).count(s.ids(x, 6, True)[0]) == 1


def test_uniform_candidate():
    n = 4
    samples = np.zeros((n, n + 1, s.runs.WIDTH), np.float32)
    logits = {k: np.zeros((n, n), np.float32) for k in s.ARMS}
    hist = {k: Counter() for k in s.ARMS}
    report = {k: s.summary() for k in ("all", "collision", "remain")}
    s.inspect(samples, n, 2, 3, logits, report, hist)
    for r in report.values():
        assert r["queries"] == dict(n=1, gains=0, losses=0)
        for arm in s.ARMS:
            info = r[arm]
            assert info["strict"] == 0 and info["inclusive"] == 1 and info["first"] == 0
            assert info["loss"] == pytest.approx(log(6))
            assert info["loss_floor"] == pytest.approx(info["loss"])
            assert info["duplicate"] == 5 and info["ideal_mass"] == 1 / 6
