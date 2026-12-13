from copy import deepcopy
import pytest
import numpy as np
import json

from research import audit_stream_flow as check
from research import grade_stream_flow as grade


def test_intervals_match():
    rng = np.random.default_rng(11)
    for values in (rng.normal(size=46), np.arange(-5, 5), np.zeros(1)):
        record = grade.differences(values)
        drift = []
        assert check.intervals(values, record, drift) == 1 and max(drift) < 1e-12
        record["interval"][0] = float(np.nextafter(record["interval"][0], np.inf))
        assert check.intervals(values, record, drift) == 1
        altered = deepcopy(record)
        altered["interval"][0] += 1e-12
        with pytest.raises(AssertionError):
            check.intervals(values, altered, drift)
        record["ties"] += 1
        with pytest.raises(AssertionError):
            check.intervals(values, record, drift)


def test_cell_address_integrity():
    one = dict(
        key=0,
        photo="q",
        file="r",
        style="clean",
        transcript="ab\ncd",
        projected="ab!cd",
        layout=[
            ((1, 2, 3, 4), "ink"),
            ((3, 2, 6, 4), "ink"),
            (None, "layout"),
            ((1, 5, 3, 7), "ink"),
            ((3, 5, 6, 7), "ink"),
        ],
    )
    other = dict(one, style="noisy")
    items = [one, other]
    net = grade.out.flow.Model().eval()
    bounds = json.loads(json.dumps([grade.out.interpret(net, v) for v in items]))
    assert check.aligned([], items, bounds)["cuts"] == 2
    damaged = deepcopy(bounds)
    damaged[1]["versions"]["learned-field"] = "aBCD"
    with pytest.raises(AssertionError):
        check.aligned([], items, damaged)
    gold = {0: dict(collection="x", text="a c\nd")}
    rows = list(grade.details(bounds, gold))
    card = grade.sheet(rows, [0])
    assert check.audit_docs(bounds, gold, rows, card, []) == 6
    rows[0]["retained"] += 1
    with pytest.raises(AssertionError):
        check.audit_docs(bounds, gold, rows, card, [])
