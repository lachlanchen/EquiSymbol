"""A rate is allowed to drift. Its visible witness must remain the same."""

from collections import Counter

import numpy as np
import pytest


from research.reading_lists import paired, seal


def test_payload():
    prior = dict(
        rates="old",
        mode=dict(
            pooled=[dict(start=1, end=3, mass=0.708, witness=0.54)], inspected=[2]
        ),
        items=[dict(original="a", display="b", boxes=[1, 3], probability=0.6)],
    )
    newer = dict(
        prior, rates="new", items=[dict(prior["items"][0], probability=0.60000002)]
    )
    assert paired.actions(prior) == paired.actions(newer)
    for change in (dict(display="c"), dict(original="b"), dict(boxes=[1, 4])):
        changed = dict(newer, items=[dict(newer["items"][0], **change)])
        assert paired.actions(prior) != paired.actions(changed)
    assert paired.actions(prior) != paired.actions(
        dict(newer, mode=dict(newer["mode"], inspected=[2, 3]))
    )


def test_drift():
    first = np.ones(108)
    other = first.copy()
    other[0] += 2.0e-6
    other[-1] -= 2.0e-6
    counters = Counter()
    seal.compare_rates(first, other, counters)
    assert counters["totals_changed"] == counters["occurrences_changed"] == 1
    for u, v in [(1.0, 1.0002), (1.0e-14, 1.0e-15), (1.0, np.inf)]:
        first[0] = u
        other[0] = v
        with pytest.raises(AssertionError):
            seal.compare_rates(first, other, counters)


def test_count_partition():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    prior = json.loads((root / "evidence/stream-v1/answer-sets/seal.json").read_bytes())
    all_views = prior["counts"]["pooled"]
    assert len(all_views) == 5 and "missing" not in all_views["typed"]
    for history in all_views.values():
        run = Counter(
            records=4634, answers=history["answers"], rates=96 * history["sites"]
        )
        run["missing"] = 4634 - run["answers"]
        paired.reconcile(run, history)
        with pytest.raises(AssertionError):
            paired.reconcile(run, dict(history, missing=1))
        with pytest.raises(AssertionError):
            paired.reconcile(run, dict(history, sites=history["sites"] - 1))
        with pytest.raises(AssertionError):
            paired.reconcile(
                Counter(run, answers=run["answers"] - 1),
                dict(history, answers=run["answers"] - 1),
            )
