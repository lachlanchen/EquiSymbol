"""Paired evidence checks require a whole two-print record before masking."""

import numpy as np
import pytest

from research.reading_cycle import access as a, grade


def rows(n):
    for i in range(n):
        views = []
        for face in (0, 1):
            group = {}
            for j, k in enumerate(a.a.ARMS):
                for v, z in enumerate([*a.ROUTES, "reverse"]):
                    hit = (i + face * j + v) % 7 < 3 if i else (not v and k == "cycle")
                    group[a.accessor(k, z)] = dict(
                        choice=int(not hit),
                        exact=hit,
                        ink=True,
                        correct=hit,
                        stop="complete",
                        tie=False,
                    )
            views.append(group)
        yield dict(
            doc=str(i),
            id=str(i),
            section="test",
            index=0,
            absent=False,
            views=views,
            hits={k: all(r[k]["exact"] for r in views) for k in views[0]},
        )


def test_masks_and_differences():
    data = list(rows(23))
    result = a.summary(data)
    assert a.verified(result, grade.report(data, "test")) == 11
    contrast = result["contrasts"]["cycle-transfer-difference-no_question"]

    def delta(r):
        y = r["hits"]
        return (
            int(y["cycle"])
            - y["transfer"]
            - y["cycle_no_question"]
            + y["transfer_no_question"]
        )

    v = np.asarray(list(map(delta, data)))
    rng = np.random.default_rng(20270113)
    limits = np.percentile(
        v[rng.integers(len(v), size=(10000, len(v)))].mean(1), [2.5, 97.5]
    )
    assert contrast["counts"] == v.sum() and contrast["estimate"] == v.mean()
    np.testing.assert_allclose(contrast["limits"], limits)
    assert a.replies(data[:1])[0]["cycle"]["strict"] == 1
    row = data[0]
    row["views"][0]["cycle_no_passage"]["exact"] = True
    box = a.replies(data[:1])[0]["cycle"]
    assert box["strict"] == 0 and box["patterns"]["100"] == 1


def test_unrelated_questions_are_never_independent_repeats():
    data = list(rows(2))
    data[1]["doc"] = data[0]["doc"]
    with pytest.raises(AssertionError):
        a.replies(data)
    data[1]["doc"] = "other"
    data[0]["hits"]["cycle"] = False
    with pytest.raises(AssertionError):
        a.replies(data)
