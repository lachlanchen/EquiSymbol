import numpy as np
import pytest

from research.audit_stream_fill_names import (
    table,
    gaps,
    common,
    pair,
    site_calibration,
    group,
    START,
    SITES,
)


def test_threshold_is_inclusive_and_not_a_claim_of_accuracy():
    p = np.array([0, 0.5, 0.8, 0.95, 0.99, 1])
    ok = np.array([False, False, False, True, True, False])
    entries = table(p, ok)["levels"]
    assert [v["offered"] for v in entries.values()] == [6, 5, 4, 3, 2]
    assert entries["80"]["incorrect"] == 2
    assert entries["80"]["accuracy"] == 0.5
    assert site_calibration(p, ok)["bins"][9]["total"] == 3
    assert table(p[:0], ok[:0])["levels"]["0"]["accuracy"] is None
    with pytest.raises(ValueError):
        table(np.array([np.nan]), np.array([False]))


def test_agreement_counts_confident_wrong_names():
    ref = np.arange(SITES.size)[None, :]
    p = np.full(ref.shape, 0.8)
    u, v = ref.copy(), ref.copy()
    u[0, START[2] + 2] = v[0, START[2] + 2] = 999
    v[0, START[3]] = 909
    p[0, START[-1]] = 0.79

    def prep(ids):
        return ids, ids == ref, p, gaps(ids == ref, np.logical_and), gaps(p, np.minimum)

    outcome = common(prep(u), prep(v))
    assert outcome["agree"] == len(START) - 2 and outcome["disagree"] == 1
    assert outcome["both_wrong"] == 1 and outcome["both_right"] == len(START) - 3
    assert outcome["pairs"]["only_first"] == 1
    with pytest.raises(ValueError):
        gaps(u[:, :-1], np.minimum)
    with pytest.raises(ValueError):
        pair(u, v)


def test_letter_or_number_strata():
    assert [group(c) for c in "一Ａ字3प९"] == [1, 0, 1, 2, 0, 2]
    with pytest.raises(ValueError):
        group(".")
