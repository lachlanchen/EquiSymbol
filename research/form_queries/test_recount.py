"""Exercise multiple unequal form sizes and both paired statistics."""

import copy
import pytest

from . import data, grade, recount
from equisymbol.form_ink import TYPE


def layout(lang, j):
    boxes = [[0, 0, 8, 8], [4, 12, 12, 16], [0, 55, 8, 61], [3, 68, 11, 72]]
    form = j + 20 * data.ALL.index(lang)
    labels = [
        dict(
            seen=False,
            label=boxes[h],
            box=boxes[h + 1],
            right=False,
            **{"exchange_" + k: True for k in TYPE},
        )
        for h in (0, 2)
    ]
    queries = [
        dict(
            pictures={k: k + str(i) for k in TYPE},
            **{"partner_" + k: 1 - i for k in TYPE},
        )
        for i in range(2)
    ]
    records = [
        dict(
            request=q["pictures"][k],
            key=2 * i,
            single=3,
            right=1,
            address=2 * i + 1 if j < 2 else 3,
            position=boxes[2 * i + 1 if j < 2 else 3],
        )
        for k in TYPE
        for i, q in enumerate(queries)
    ]
    records.append(dict(address=3))
    return (
        dict(id=form, lang=lang, source="original", queries=queries),
        dict(id=form, references=labels, different=True),
        dict(id=form, source="original", proposals=boxes, replies=records),
    )


def test_rounded_boundary_and_both_prints():
    assert recount.overlap([1, 0, 2, 1], [0, 0, 2, 1])["hit"] == 1
    assert recount.overlap([1, 0, 2, 1], [0, 0, 2, 1])["coverage"] == 0.5
    rows = []
    for lang in data.ALL:
        for j in range(2 + data.ALL.index(lang) % 3):
            task = layout(lang, j)
            expected = list(grade.align(*task))
            assert list(recount.compare(*task)) == expected
            rows.extend(expected)
    old = grade.report(rows)
    new = recount.confirm(rows, old)
    assert new["intervals"] == 648 and new["max_interval_error"] < 1e-12
    broken = copy.deepcopy(old)
    broken["prints"]["sans"]["groups"]["all"]["full"]["equal"]["intervals"][
        "over_single"
    ][0] += 0.01
    with pytest.raises(AssertionError):
        recount.confirm(rows, broken)
