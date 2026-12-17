"""Timed outputs are diagnostics. Every category of disagreement must remain visible."""

from .emit import compare_repeat


def test_threshold_and_score():
    gate = {"confidence": {"threshold": 0.25}}
    ref = dict(failure=None, right=7, scores={"confidence": 0.25}, decisions={"confidence": True})

    def compare(p, j):
        return compare_repeat(dict(failure=None, right=j, scores={"confidence": p}), ref, None, gate)

    assert compare(0.25, 7)["identical"]
    x = compare(0.2500001, 7)
    assert x["visible"] and x["policy"] and not x["identical"] and x["drift"]["confidence"] > 0
    x = compare(0.2499999, 7)
    assert x["visible"] and not x["policy"] and not x["identical"]
    assert not compare(0.25, 8)["visible"]


def test_failed_repeat():
    failed = dict(failure="width", detected=1008)
    assert compare_repeat(failed, failed, None, {})["identical"]
    assert not compare_repeat(failed, dict(failure=None, detected=9), None, {})["visible"]
