"""Count a diverted selection only with an unambiguous intended site."""

from collections import Counter
from research.line_binding.placement import diagnose, pack


def example(typed, read, span, subject="t"):
    return diagnose(tuple(typed), list(read), subject, span, [c == "?" for c in read], " ")


def test_wrong_shape_and_wrong_pointer_are_different():
    missing, _ = example("btz", "bxz", (1, 2))
    assert missing["chosen_wrong"] and not missing["missed_correct"]
    diversion, shape = example("btz", "?tz", (0, 1))
    assert shape == "?" and diversion["raw"] and diversion["absent"] and diversion["before"]
    after, _ = example("btz", "btz", (2, 3))
    assert after["present"] and not after["absent"] and after["after"]
    right, _ = example("btz", "btz", (1, 2))
    assert right["chosen_correct"] and right["selected"]
    wrong, _ = example("btz", "bxz", (0, 1))
    assert wrong["missed_wrong"] and not wrong["selected"]
    group = pack(missing + diversion + after + right + wrong, Counter("?"))
    assert group["counts"]["missed_correct"] == 2
    assert group["distinct_absent"] == group["max_absent"] == 1


def test_missing_multiple_and_ambiguous():
    many, _ = example("btz", "btz", (0, 2))
    assert many["multiple"] and many["overlap"]
    missing, _ = example("btz", "btz", None)
    assert missing["missing"] and missing["visible"]
    repeated, _ = example("tt", "tt", (1, 2))
    assert repeated["multi"] and repeated["selected"]
    two, _ = example("btz", "bttz", (1, 2))
    assert two["ambiguous_or_deleted"] and two["selected"]
    deleted, _ = example("btz", "bz", (0, 1))
    assert deleted["ambiguous_or_deleted"] and not deleted["visible"]
    summary = pack(many + missing + repeated + two + deleted, Counter())
    assert summary["counts"]["n"] == 5 and summary["max_absent"] == 0
