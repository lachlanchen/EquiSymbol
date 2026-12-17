"""Test the joint criterion and archive parser independently of trained weights."""

from itertools import product

import pytest

from research.printed_pairs import score as g


def examples():
    rows = []
    for i, k in enumerate(g.s.q.r.NAMES):
        for f, v, j in product(g.FACES, g.QUALITY, range(2)):
            scores = {}
            for arm in g.ROUTES:
                success = arm in ("typed", "point", "paired")
                scores[arm] = dict(
                    exact=success, spelling=success, both_criteria=success, failure=False, unmapped=False
                )
            rows.append(dict(article=i, key=k, face=f, quality=v, slot=j, grades=scores))
    return rows


def test_compare_with_both_prints_and_joint_questions():
    rows = examples()
    summary = g.reduce(rows, (10, 10))
    assert summary["eligible_for_replay"] == "point"
    assert not summary["uncertainty"]
    assert summary["strata"][g.LANG[0]]["all"]["counts"]["paired"]["both_locations"] == 4
    for x in rows:
        if x["slot"] == 1:
            x["grades"]["point"]["exact"] = False
            x["grades"]["point"]["both_criteria"] = False
    summary = g.reduce(rows, (10, 10))
    assert summary["uncertainty"]
    assert summary["eligible_for_replay"] == "paired"
    assert summary["strata"][g.LANG[0]]["all"]["counts"]["point"]["both_locations"] == 0
    assert g.reduce(rows, (10, 11))["eligible_for_replay"] is None
    with pytest.raises(AssertionError):
        g.cube(rows[1:], rows[0]["key"])


def test_over_96_cells_applies_to_questions_only():
    q = g.replay.Folio((g.replay.Glyph(1, 1, bytes(4)),) * 255)
    b = g.obs.m.run.original.serialize(q)
    assert g.unmatched_question(b) == q
    with pytest.raises(ValueError):
        g.replay.picture(b)
    with pytest.raises((ValueError, AssertionError)):
        g.unmatched_question(b + b"extra")
