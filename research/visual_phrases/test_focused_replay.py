"""A timing claim is lost even for an unchanged word with different evidence."""

import json

import pytest
from . import focused_replay as m


def scan(x):
    return dict(
        n=1,
        confidence=[x],
        boxes=[[1, 2, 4, 6]],
        choices=[None],
        original="source",
        anonymized="preserved",
        size=[10, 12],
    )


def test_confidence_only():
    first = scan(0.118)
    assert m.scan_identity(first, scan(0.118009))[0]
    assert not m.scan_identity(first, scan(0.118011))[0]
    assert not m.scan_identity(first, first | dict(choices=[18]))[0]
    assert not m.scan_identity(first, first | dict(original="other"))[0]
    assert not m.scan_identity(first, first | dict(boxes=[[1, 2, 3, 6]]))[0]
    assert not m.scan_identity(first, None)[0]
    with pytest.raises(ValueError):
        m.scan_identity(first, scan(float("nan")))


def test_same_spelling_wrong_crop():
    def verify(a, b, data):
        def lookup(i, kind, key):
            if key is None:
                return None
            if kind == "crops":
                return json.dumps(scan(0.118 + i * 1e-6)).encode()
            return data[i][key]

        return m.equivalent(a, b, lookup)

    a = dict(
        error=None,
        score=0.105,
        left=2,
        right=4,
        scan="r",
        spelling="a",
        holes=[0],
        visual="v",
        evidence="e",
    )
    b = a | dict(score=0.105003, scan="s")
    pictures = dict(v=b"reading", e=b"original")
    pair = [pictures, pictures]
    assert verify(a, b, pair)["same"]
    assert not verify(a, b | dict(score=0.10503), pair)["same"]
    assert not verify(a, b | dict(holes=[]), pair)["same"]
    assert not verify(a, b | dict(left=3), pair)["same"]
    assert not verify(a, b, [pictures, pictures | dict(e=b"replacement")])["same"]
    assert not verify(a, b, [pictures, pictures | dict(v=b"replacement")])["same"]
    assert verify(dict(error="camera"), dict(error="camera"), pair)["same"]
    assert not verify(dict(error="camera"), dict(error="width"), pair)["same"]


def test_one_bad_repeat():
    records = [
        dict(
            format=fmt,
            condition=c,
            same=True,
            scan=True,
            fields=True,
            pictures=dict(visual=True, evidence=True),
            confidence=0.0,
            probability=0.0,
            repeats=3 * int(i < 128 and c == "aligned"),
            stable=3 * int(i < 128 and c == "aligned"),
        )
        for fmt in m.r.VIEWS
        for c in m.emit.base.large.ASK
        for i in range(770)
    ]
    assert m.summarize(records)["complete"]
    next(row for row in records if row["stable"])["stable"] = 2
    assert not m.summarize(records)["complete"]


def test_transfer_uses_sensor_clock():
    tag = m.replay.native(m.ARM, "clean", "aligned")
    sample = dict(slot=1, exact=False, spelling=True, both_criteria=False, timing=[{}, {}, {}])
    records = [dict(id="i", key="k", scores={tag: [None, sample]})]
    rerun = dict(
        id="i",
        key="k",
        slot=1,
        ordinal=0,
        format="clean",
        condition="aligned",
        timing=[dict(sweep=i, verified=True, ns=1000 + i, physical=800) for i in range(3)],
    )
    m.apply_clock(records, [rerun])
    assert [x["ns"] for x in sample["timing"]] == [1000, 1001, 1002]
    assert all(x["spelling"] and not x["both_criteria"] and x["identical"] for x in sample["timing"])
    rerun["timing"][0]["verified"] = False
    with pytest.raises(AssertionError):
        m.apply_clock(records, [rerun])
