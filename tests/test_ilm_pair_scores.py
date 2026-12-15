"""Synthetic matched identities. Does not access the original labels or weights."""

import json
import numpy as np
import pytest
from research import grade_ilm_pairs as s, recount_ilm_pairs as independent


def entry(key, other, year, y):
    return dict(
        id=key,
        donor=other,
        answer=year,
        heading_box=[10, y, 40, y + 10],
        date_box=[40, y, 80, y + 10],
        heading_cells=[[10 * j, y, 10 * j + 10, y + 10] for j in range(1, 4)],
        date_cells=[[10 * j, y, 10 * j + 10, y + 10] for j in range(4, 8)],
        extra=[[89, y + 5]],
    )


def example():
    boxes = [[10 * i, y, 10 * i + 10, y + 10] for y in (0, 10) for i in range(1, 9)]
    grid = s.regions.Grid(boxes, [0] * 8 + [1] * 8)
    entries = [entry("a", "b", "1400", 0), entry("b", "a", "1401", 10)]
    return entries, grid


def reply(x, y):
    return dict(stop="complete", positions=[x, y])


def test_role_ink_and_neighbors():
    (e, f), grid = example()
    query = {"role": "date"}

    def verify(a, b, q=query):
        x = s.verdict(reply(a, b), q, e, [f], grid)
        json.dumps(x)
        return x

    assert verify(99, 2)["strict"]
    assert verify(100, 2)["joint"] and not verify(100, 2)["strict"]
    assert verify(98, 2)["joint"] and not verify(98, 2)["strict"]
    assert verify(2, 99)["both_reversed"] and verify(2, 99, {"role": "heading"})["joint"]
    assert verify(99 + 256, 2 + 256)["other"]
    assert verify(99, 2 + 256)["one_wrong_person"]
    assert verify(-2, -2)["refused"]
    assert verify(-2, 2)["part_refusal"] and verify(-2, 2)["one"]
    with pytest.raises(ValueError):
        verify(99, 8)
    assert s.locate([[0, 0, 20, 10]], [0, 0, 10, 10])
    assert not s.locate([[0, 0, 20, 5]], [0, 0, 20, 10])
    assert not s.inside([[0, 0, 9, 10], [11, 0, 20, 10]], [[9, 2], [10, 3], [11, 10]])


def roster(optical=True):
    people, grid = example()
    queries = []
    answers = {}
    for j, e in enumerate(people):
        for form in s.data.STUDY:
            for role in s.data.KEYS:
                for view in s.data.VIEWS:
                    i = str(len(queries))
                    q = dict(id=e["id"], form=form, role=role, view=view, query=i)
                    queries.append(q)
                    answers[i] = {}
                    for arm in s.freeze.CLASSES:
                        pair = [99 + 256 * j, 2 + 256 * j]
                        if role == "heading" and (arm == s.LAST or j == 0):
                            pair.reverse()
                        if view != "present":
                            pair = [-2, -2]
                        answers[i][arm] = reply(*pair) if optical else dict(stop="camera")
    actual = independent.replay(
        dict(page=1, n=16 if optical else 0, group="g", subjects=["a", "b"], queries=queries),
        dict(page=1, answers=answers),
        dict(page=1, group="g", entries=people),
        (grid.boxes.tolist(), grid.lines.tolist()) if optical else ([], []),
        {"1400"},
    )
    expected = list(
        s.page_rows(
            dict(page=1, group="g", subjects=["a", "b"], queries=queries),
            dict(page=1, answers=answers),
            dict(page=1, group="g", entries=people),
            grid if optical else None,
            {"1400"},
        )
    )
    assert expected == actual[0] and sum(actual[2].values()) == int(optical) * 2
    return expected


@pytest.mark.parametrize("optical", [True, False])
def test_all_cohorts(optical):
    rows = roster(optical)
    assert len(rows) == 256
    tables = {a: s.outcomes(x for x in rows if x["arm"] == a)[1] for a in s.freeze.CLASSES}
    summary = s.compare_via_families(tables, 606282)
    json.dumps(summary, allow_nan=False)
    summary2 = independent.statistics(
        rows,
        json.loads(
            json.dumps(
                dict(
                    comparison=summary,
                    counts={
                        a: s.outcomes(x for x in rows if x["arm"] == a)[0] for a in s.freeze.CLASSES
                    },
                )
            )
        ),
        606282,
    )
    assert summary2["maximum"] == 0 and summary2["paired"] == 184

    assert summary["gain"] == optical
    c = summary["counts"]
    assert c[s.FIRST]["familiar/turns"]["hits"] == 2 * optical
    assert c[s.LAST]["changed/different"]["hits"] == 8 * optical
    assert c[s.FIRST]["familiar/absent"]["hits"] == 8 * optical
    assert c[s.LAST]["familiar/among_new_year"]["n"] == 4
    assert c[s.LAST]["familiar/among_optical"]["n"] == 8 * optical
    assert summary["contrasts"]["main/familiar/turns"]["ci"] == [0.5 * optical] * 2
    assert summary["contrasts"]["main/familiar/among_optical"]["empty"] == int(not optical) * 10000
    decision = s.decide({k: dict(comparison=summary) for k in ("dev", "test")})
    assert decision["preferred"] == (s.LAST if optical else None)


def test_group_draw_is_person_weighted():
    # Member b and its two clones share a page family.
    rows = roster()
    tables = {a: s.outcomes(x for x in rows if x["arm"] == a)[1] for a in s.freeze.CLASSES}
    for arm in tables.values():
        arm["a"]["group"] = "other"
        arm.update({"b1": arm["b"], "b2": arm["b"]})
    out = s.compare_via_families(tables, 606283)
    z = out["counts"][s.FIRST]["familiar/turns"]
    assert z["equal"] == 0.5 and z["mean"] == 0.25
    assert out["contrasts"]["main/familiar/turns"]["ci"] == [0.0, 1.0]
    assert not out["gain"]
    assert np.isfinite(out["contrasts"]["main/changed/turns"]["estimate"])
