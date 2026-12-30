"""Tests that do not read a CoQA example or restore a trained network."""

import numpy as np
import pytest
from research.photographed_turns import emit, grade, check, seal, reserve, study


def test_fields():
    pairs = [emit.setup(k) for k in study.ARMS]
    assert pairs == [(0, 0), (1, 0), (0, 1), (1, 1), (1, 1), (0, 0)]
    with pytest.raises(ValueError):
        emit.setup("unknown")
    d = dict(story="a", questions=[dict(question="x")] * 12)
    assert reserve.texts(d | {"prior": False}) == ("a", ["x"] * 4)
    assert all(q.endswith("\nx") for q in reserve.texts(d | {"prior": True})[1])


def test_rotation_order():
    rows = [
        dict(
            index=i,
            group="archive" if i % 2 else "remaining",
            domain="news",
            story=str(i),
            id=i,
        )
        for i in range(6)
    ]
    counts = reserve.rotate(rows)
    assert counts == {"archive/news": 3, "remaining/news": 3}
    assert [x["donor"] for x in rows] == [2, 3, 4, 5, 0, 1]
    with pytest.raises(AssertionError):
        reserve.rotate(rows[:3])


def test_256_limit_and_reset():
    frame = dict(
        stop="complete",
        seconds=0.1,
        reply_time=0.08,
        probability=0.1,
        question=dict(marks=55),
    )
    assert seal.history(frame | dict(turn=1, previous=False, combined=55), 0, 0) == (
        55,
        1,
    )
    assert seal.history(frame | dict(turn=2, previous=True, combined=256), 200, 1) == (
        55,
        2,
    )
    assert seal.history(frame | dict(turn=2, previous=False, combined=55), 201, 1) == (
        55,
        2,
    )
    assert seal.history(
        dict(stop="unavailable", seconds=0.1, message="missing"), 55, 2
    ) == (0, 0)
    with pytest.raises(AssertionError):
        seal.history(frame | dict(turn=2, previous=True, combined=257), 201, 1)


def test_invalid_answer_scores_zero_without_reference():
    for x in (None, "", " ", "\t"):
        assert grade.judge(dict(answer=dict(text=x)), None, None, 1) == dict(
            f1=0, em=0, valid=False
        )


def test_unequal_stories_and_factorial():
    stories = [dict(domain=d) for d in "aabbb"]
    turns = np.array([0, 0, 1, 2, 3, 4, 4, 4])
    rng = np.random.default_rng(125)
    y = rng.random((len(turns), 6, 2))
    report = grade.paired(y, turns, grade.weights(stories))
    assert report["joint"]["f1"]["delta"] == pytest.approx(
        report["passage"]["f1"]["delta"] + report["question"]["f1"]["delta"]
    )
    v = {(i, j): arr for j, (i, arr) in enumerate(zip(turns, y, strict=True))}
    arms = {
        a: dict(f1=z[0], em=z[1], n=len(turns))
        for a, z in zip(study.ARMS, y.mean(0), strict=True)
    }
    assert (
        check.totals(
            v, list("aabbb"), lambda t: True, dict(arms=arms, contrasts=report)
        )
        < 1e-12
    )


def test_decision_strict_and_coverage():
    q = dict(
        all=dict(arms=dict(lines=dict(coverage=0.95))),
        later=dict(
            contrasts={
                k: dict(f1=dict(ci=[0.00001, 0.1])) for k in ("joint", "matched")
            }
        ),
    )
    drift = dict(text_drift=0, status_drift=0)
    assert grade.decide(q, drift)["application"]
    assert not grade.decide(q, drift | dict(text_drift=1))["application"]
    q["later"]["contrasts"]["joint"]["f1"]["ci"][0] = 0.0
    assert not grade.decide(q, drift)["application"]
