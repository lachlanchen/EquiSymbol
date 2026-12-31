"""Require both fidelity and wallclock / energy, including all three passes."""

import pytest
from research.line_replay.check import estimate, gate
from research.line_replay.measure import ARMS, sequence


def test_aggregation():
    values = {
        (r, j, a): dict(
            calls=[dict(ns=int(f * 1e6))], wall=int(1e9), board=dict(joules=f)
        )
        for r in range(3)
        for j in range(12)
        for a, f in zip(ARMS, (10, 9, 8), strict=True)
    }
    t = estimate(values)
    assert t["ratios"]["graph"]["seconds"]["estimate"] == pytest.approx(1.25)
    assert t["arms"]["graph"]["seconds"] == pytest.approx(0.096)
    assert t["arms"]["graph"]["n"] == 36
    assert t["arms"]["indexed"]["joules"] == 120
    for arm in ARMS:
        for j in range(12):
            assert {sequence(r, j).index(arm) for r in range(3)} == {0, 1, 2}


def test_visible_and_timing_criteria():
    m = {"v": dict(n=1, disagreements=0)}
    d = {
        "ratios": {
            "graph": {
                k: dict(estimate=1.25, interval=[1.2, 1.3])
                for k in ("seconds", "joules")
            }
        }
    }
    assert gate(m, d, True)["qualified"]
    assert not gate(m, d, False)["qualified"]
    m["v"]["disagreements"] = 1
    assert not gate(m, d, True)["qualified"]
    m["v"]["disagreements"] = 0
    d["ratios"]["graph"]["joules"]["interval"][0] = 1
    assert not gate(m, d, True)["qualified"]
