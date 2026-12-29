"""An attractive answer on the wrong sheet never validates a drawing series."""

import numpy as np
import pytest

from equisymbol.document_eye import history, inquiry
from research.history_inquiry import check, grade, study as t


def case(i):
    record = {"items": [{"box": [0, 0, 4, 8], "label": "x"}]}
    truth = dict(answers=["Ａ"], labels=["x"], boxes=[[0, 0, 4, 4]], png="a")
    written = dict(answer=dict(valid=True, text="a!", stop="stop"))
    physical = {
        "1": dict(plate={"source": record}, written=written),
        "2": dict(plate={"source": record}, written=written),
    }
    addresses = dict(
        named=1, joint=1, heading=None, context=2, pictured=1, given=1, exchanged=2
    )
    row = dict(
        i=i,
        key="id1",
        edition=t.BOOKS[i // 24],
        addresses=addresses,
        actual=physical,
        queries=dict(changed={k: addresses[k] for k in t.RANK}),
    )
    src = dict(
        book=row["edition"],
        language="en" if i % 3 == 2 else "zh",
        page=1,
        id=row["key"],
        png="a",
    )
    return row, truth, src


def verify(row, ref, s):
    results = grade.mark(row, ref, s)
    for k in t.PRETTY:
        checked = check.recount(row, s, ref, k)
        assert all(results["routes"][k][event] == v for event, v in checked.items())
    return results["routes"]


def test_answers_source_and_drawing_threshold():
    row, ref, s = case(0)
    r = verify(row, ref, s)
    assert not r["heading"]["returned"]
    assert r["named"]["stages"] and not r["named"]["fact"]
    assert r["context"]["fact"] and not r["context"]["page_fact"]
    assert r["joint"]["strict"] and r["joint"]["matches"] == [0.5]
    ref["labels"][0] = "y"
    a = verify(row, ref, s)
    assert a["joint"]["joint"] and not a["joint"]["strict"]
    ref["boxes"][0][3] = 3
    b = verify(row, ref, s)
    assert b["joint"]["page_fact"] and not b["joint"]["joint"]
    reply = row["actual"]["1"]["written"]["answer"]
    reply.update(stop="length")
    assert not verify(row, ref, s)["joint"]["fact"]
    reply.update(stop="close", text="A b")
    assert not verify(row, ref, s)["joint"]["fact"]


def test_two_corpus_intervals():
    examples = [case(i) for i in range(48)]
    for i in range(7):
        examples[i][0]["addresses"]["joint"] = 2
    summary = grade.numbers([grade.mark(*x) for x in examples])
    data = [{k: check.recount(y, s, r, k) for k in t.PRETTY} for y, r, s in examples]
    assert check.intervals(data, summary["contrasts"]) == 31
    assert (
        summary["decision"]["enable_joint"] and not summary["decision"]["above_picture"]
    )
    assert not summary["decision"]["given_uses_page"]


def test_verify_all_tails_from_dense_matrix():
    entries = [
        (0, 1, dict(probability={"a": 0.625}, ceiling=0.25)),
        (1, 2, dict(probability={"b": 0.5}, ceiling=0.375)),
    ]
    layer = history.Directory(
        [dict(edition="A", page=n, **info) for _, n, info in entries], 3
    )
    q = dict(weights=dict(a=0.75, b=0.125))
    row = inquiry.decide(layer, q["weights"], "A", [5.0, 4.0], trace=True)
    assert row["joint"] == 1
    row.update(
        heading=1,
        proposal=q,
        selection=layer.rank(q, "A"),
        prose=[5.0, 4.0],
        dense=[0.25, 0.625],
        pictured=2,
    )
    matrix = np.array([[[0.625, 0.125, 0.25]], [[0.375, 0.5, 0.125]]])
    args = (row, entries, dict(a=0, b=1, c=2), matrix)
    assert check.rebuild(*args)["bounds"] == 2
    matrix[1, 0, 0] = 0.49
    with pytest.raises(AssertionError):
        check.rebuild(*args)
