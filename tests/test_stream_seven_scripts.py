from hashlib import sha256
import pytest
from research.prepare_stream_seven_scripts import assign, verify


def row(s, c, pic, name=1):
    return dict(
        name=f"images/U+{ord(c[0]):04X}/J/{name}.jpg",
        sha=sha256(pic).hexdigest(),
        length=len(pic),
        labels=[[s, c]],
        tasks=["script", "headword"],
    )


def test_conflict_is_determined_over_all_addresses_including_unsampled():
    anchor = row("甲骨文", "太", b"a")
    conflict = row("甲骨文", "大", b"a")
    conflict["tasks"] = []
    keep = row("甲骨文", "日", b"c")
    result, summary, rejected = assign([keep, anchor, conflict])
    assert len(result) == summary["oracle"]["selected"] == 1
    assert result[0]["c"] == "日"
    assert rejected == {"without_both": 1, "conflicting_or_missing": 1}


def test_dedup_does_not_depend_on_order_or_make_unicode_corrections():
    rows = [
        row("篆书", "字", b"a"),
        row("篆书", "字", b"b", 2),
        row("草书", "字", b"c"),
        row("草书", "字\u200c", b"d", 2),
    ]
    result, tally, bad = assign(rows)
    assert len(result) == 2
    assert tally["seal"] == dict(addresses=2, heads=1, selected=1)
    assert bad["not_one_matching_scalar"] == 1
    assert assign(rows[::-1]) == (result, tally, bad)
    with pytest.raises(ValueError, match="digest mismatch"):
        verify(rows[0], b"x")


def test_raw_physical_conservation_and_first_class_reading_are_different():
    from research.check_stream_seven_scripts import status, summary, wilson

    a = dict(
        sign=None,
        visual={"retained": True},
        text="\ufffc",
        diagnostic=["天", "太"],
        category="seal",
        original=True,
    )
    ref = dict(c="太", script="seal")
    r = status(ref, a, 0, {"天", "太"})
    assert r["raw_list"] and r["transport"] and r["raw_script"]
    assert not (r["raw_read"] or r["accepted"] or r["script_correct"] or r["exact"])
    a.update(
        sign={"category": "seal", "candidates": ["太", "夫"]}, text="太", strict="\ufffc", veto=True
    )
    ok = status(ref, a, 9, {"天", "太"})
    assert ok["correct_accepted"] and ok["alternative"] and ok["script_correct"] and not ok["strict"]
    out = summary([r, ok, status(ref, {}, None, {})])
    assert (out["n"], out["exact"], out["accepted"], out["precision"], out["close"]) == (3, 1, 1, 1, 1)
    assert wilson(0, 0) is None
    assert wilson(40, 80)[0] < 0.5 < wilson(55, 80)[0]
