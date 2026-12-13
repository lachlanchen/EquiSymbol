"""Readings and pixels have different identity conditions on an edited page."""

import numpy as np
import pytest

from research import grade_stream_editions as grade


def test_answer_with_an_unknown_and_an_incorrect_reading():
    def record(left, right, key):
        return {"arms": {"image": dict(left=left, right=right, sha256=key)}}

    old = record(0, 2, "old")

    def answer(row, text="日永水"):
        return grade.answer(row, "image", "日水水", text, {"水"}, ["日水"], (100, 200, 200), old)

    first = answer(record(0, 2, "new"))
    assert first["uses_mark"] and first["changed_return"]
    assert first["exact"] and first["mistaken_mark"] and not first["reading_exact"]
    with pytest.raises(AssertionError):
        answer(record(0, 2, "old"))  # Identical placement, stale packet
    other = answer(record(1, 3, "wrong"), "日日水")
    assert other["reading_exact"] and not other["exact"] and not other["same_address"]
    missing = answer({"arms": {"image": None}})
    assert not missing["valid"] and not missing["exact"]


def test_all_answer_spellings_including_repeat_and_alias():
    assert list(grade.occurrences("AAAA", "AA")) == [(0, 2), (1, 3), (2, 4)]
    x = {"arms": {"image": dict(left=3, right=4, sha256="s")}}
    assert grade.answer(x, "image", "ABCD", "ABCD", set(), ["E", "B"], (1, 2, 3, 2), x)["exact"]
    assert grade.cell_metric("ABBB", "ACBC", {"B"}) == {"correct": 1, "all": 3}
    for char in "ABRACADABRA文字":
        assert grade.substitution(73, char) == (
            grade.source.stamp("choose", 73, char) % 5 == 0,
            grade.source.stamp("sample", 73, char),
        )


def test_contrasts_resample_articles():
    a = np.array([[True, False], [False, True], [True, True]])
    b = np.array([[False, True], [True, False], [True, True]])
    r = grade.contrast(a, b)
    assert (r["gain"], r["loss"]) == (2, 2) and r["change"] == 0 and r["interval"] == [0, 0]
    assert grade.contrast(np.ones_like(a), np.zeros_like(a))["interval"] == [1, 1]
