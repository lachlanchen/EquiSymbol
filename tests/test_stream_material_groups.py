"""The same roster name denotes book pages and photographs in different panels."""

from research.grade_stream_rubbing_gate import report


def test_key_is_scoped_to_panel():
    rows = [dict(role="new", signature="a", decision=True, seconds=0.01)]
    assert report(rows, "control")["false_tablets"] == 0
    assert report(rows, "transfer")["false_tablets"] == 1
    assert report(rows, "control")["selected"] == 1
    rows[0]["role"] = "tablet"
    assert report(rows, "control")["false_tablets"] == 1
    assert report(rows, "transfer")["false_tablets"] == 0
