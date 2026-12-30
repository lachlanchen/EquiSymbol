"""Reproduce the three-collection decision on constructed scores only."""

import numpy as np
import pytest
from research.reading_together import check, grade as g, emit, study as s


def artificial():
    data = []
    for p in ("en", "zh", "coqa"):
        for j, tag in enumerate(g.tm.GROUPS if p == "coqa" else [None]):
            for i in range(2):
                for turn in range(1 + i + j):
                    for k in (*s.ARMS, "shared"):
                        v = dict(
                            panel=p, label=k, group=j * 2 + i, i=j * 2 + i, turn=turn
                        )
                        if tag is not None:
                            v["domain"] = tag
                        v["f1"] = (
                            0.5
                            + (
                                {
                                    "full": 0.1 * i,
                                    "shared": 0.25,
                                    "warm": 0.0,
                                    "branches": 0.02 * turn,
                                }[k]
                            )
                        )
                        data.append(v)
    return data


def test_paired_across_collections():
    data = artificial()
    rng = np.random.default_rng(54)
    rng.shuffle(data)
    report = dict(combined_seed=s.SEED, overall=g.macro(data))
    check.combined(data, report)
    gain = report["overall"]["warm"]
    assert 0.05 < gain["delta"] < 0.1
    assert gain["interval"][0] < gain["delta"] < gain["interval"][1]
    data[0]["f1"] = 0.3
    report["overall"]["branches"]["interval"][1] += 0.25
    with pytest.raises(AssertionError):
        check.combined(data, report)


def test_missing_turn_fails():
    data = artificial()
    with pytest.raises((ValueError, AssertionError)):
        g.macro(data[1:])


def test_average_and_application_are_different():
    arms = s.ARMS
    scores = {}
    pairs = {}
    for p in ("en", "zh", "coqa"):
        scores[p] = {}
        pairs[p] = {}
        for arm in (*arms, "shared"):
            scores[p][arm] = {
                "all": dict(
                    n=100,
                    usable=95,
                    groups=32,
                    answers=70,
                    negatives=30,
                    right_declines=12,
                    recall=0.4,
                    f1=0.67,
                )
            }
            for base in (arm + "_substitute", arm + "_alone", "joint", "words"):
                pairs[p][arm + "-" + base] = {
                    k: dict(interval=[0.001, 0.01]) for k in ("all", "later")
                }

    def report(low):
        overall = {k: dict(interval=[low, 0.02]) for k in ("branches", "warm")}
        result = g.decision(scores, pairs, overall)
        return dict(scores=scores, pairs=pairs, overall=overall, decision=result)

    values = report(0.0)
    assert check.rule(values) == ["full", "branches", "warm"]
    assert not values["decision"]["advantage"]
    pairs["coqa"]["full-words"]["all"]["interval"][0] = -0.03
    values = report(0.003)
    assert check.rule(values) == ["branches", "warm"]
    assert values["decision"]["advantage"]
    scores["en"]["shared"]["all"]["groups"] = 31
    values = report(0.003)
    assert not check.rule(values)
    assert not values["decision"]["advantage"]


def test_no_teacher_or_control_in_inference():
    for bad in ("words", "joint", "shared", ""):
        with pytest.raises(ValueError):
            emit.modes(bad)
    for k in s.ARMS:
        assert "clean" in emit.modes(k)
        assert "substitute" in emit.modes(k)
