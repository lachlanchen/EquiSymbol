"""Independent case selection and complete-path comparisons."""

import pytest
from research.field_studio import replay


def test_matched_groups():
    items = [dict(corpus=k, group=g) for k in "abc" for g in range(6)]
    cases = replay.first(items, "abc", "recall")
    assert [k for k, _ in cases] == [0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15]
    with pytest.raises(AssertionError):
        replay.first(items[:6] + items[7:], "abc", "recall")
    incomplete = items.copy()
    incomplete[6] = items[7]
    with pytest.raises(AssertionError):
        replay.first(incomplete, "abc", "recall")
    assert len(replay.first(items, "abc", "paths")) == 12


def test_paths_are_kept_apart():
    records = [dict(output=str(i), stop="eos") for i in range(9)]
    ref = replay.expected(
        "paths", dict(view="photo", paths=records, choice=dict(index=2))
    )
    assert ref["decision"] == "2"
    assert replay.compare(ref, ref)["path_strips"] == 9
    case = dict(ref, chain=[("z", "limit")] + ref["chain"][1:])
    quality = replay.compare(ref, case)
    assert quality["path_strips"] == 8 and quality["path_stops"] == 8
    assert quality["output"] and not quality["all_same"]
    assert replay.compare(None, None) == dict(unavailable=True)


def test_source_and_answer():
    row = dict(packet="paper", answers=dict(ask=dict(output="glyph", stop="limit")))
    ref = replay.expected("recall", row)
    assert ref["source"] == "paper" and ref["decision"] == "glyph"
    case = dict(ref, source="new")
    quality = replay.compare(ref, case)
    assert quality["output"] and not quality["source"] and not quality["all_same"]
    assert not replay.compare(ref, dict(ref, stop="eos"))["stop"]
