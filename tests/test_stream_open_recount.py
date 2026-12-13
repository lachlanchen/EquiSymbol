"""Use synthetic signs only, without camera or training-data access."""

import numpy as np
import pytest
from radial.stream_open_sign import pack, decode
from research import grade_stream_open_sign as primary
from research import audit_stream_open_sign as other


def test_ranks_and_codes():
    gen = np.random.default_rng(843011)
    slots = np.arange(65, 4, -2)
    query = gen.normal(size=(300, 128)).astype("f")
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    data = pack(query[:100])
    r = other.directions(data)
    assert np.max(np.abs(r - decode(data))) < 1e-7
    top, prob, *_ = primary.rank(query, decode(data), slots)
    v, rpt = other.verify_top(query, r, slots, top)
    assert np.max(np.abs(v - prob)) < 2.0e-5
    assert rpt["positions"] == 1500
    with pytest.raises(AssertionError):
        other.verify_top(query, r, slots, np.roll(top, 2, axis=0))


def test_calibration_and_intervals():
    rng = np.random.default_rng(42)
    n = 91
    confidence = rng.integers(0, 4, n) / 4
    ok = confidence >= 0.5
    ok[-7:] = False
    available = rng.random(n) > 0.15
    keys = rng.integers(0, 12, n)
    comparison = primary.compare(ok, available, available, dict(identity=keys))
    other.repeat(ok, available, keys, available, comparison)
    with pytest.raises(AssertionError):
        other.repeat(ok, available, keys, available, comparison | {"gains": -1})
    for target in (20, 85, 100):
        mask, rec = primary.selective(ok, confidence, available, target=target, development=True)
        other.precision(mask, ok, available, confidence, rec["threshold"], target)
        with pytest.raises(AssertionError):
            other.precision(~mask, ok, available, confidence, rec["threshold"], target)


def test_foreground_dice_and_ties():
    source = np.array([[0], [1], [3], [15], [128]], dtype="u1")
    targets = np.array([[3], [15], [128], [5]], dtype="u1")
    idx = np.arange(4)
    groups = [np.array([1, 2]), np.array([3]), np.array([4])]
    other.dice(source, targets, idx, np.arange(3), groups, 1, np.array([0, 1, 2, 0]))
    other.dice(source, targets, idx, np.arange(3), groups, 5, np.array([0, 1, 2, 0]))


def test_refusal_cost_and_serving_precision():
    from research.replay_stream_signs import grade

    y = np.array([-1, 0, 1, 0])
    first = np.array([0, 0, 1, 1])
    chosen = np.array([0, 1, 1, 0])
    accept = np.array([True, False, True, True])
    z = grade(y, first, ~accept, chosen, accept, y >= 0)
    assert z["gains"] == z["losses"] == 1
    assert z["absent_accepted"] == 1 and z["accepted"] == 3
    assert z["correct_accepted"] == 2 and z["changed_slot"] == 2
    assert z["decisions_changed"] == 4
    with pytest.raises(AssertionError):
        grade(y, first, accept, y, accept, y >= 0)
