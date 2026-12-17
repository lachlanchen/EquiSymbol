"""Checks for false positives caused by release formatting or repeated passages."""

import pytest

from .sources import available, group, guard_run, intervals, partition, save, load_rows


def item(s="b", at=1, no=False):
    return {
        "id": "question",
        "question": "which?",
        "is_impossible": no,
        "answers": [{"answer_start": at, "text": s}],
    }


def test_do_not_read_negative_distractors():
    assert intervals("abc", item(no=True)) == ([], "absent")
    assert intervals("abc", {"is_impossible": True, "answers": [None]}) == ([], "absent")
    with pytest.raises(ValueError):
        intervals("abc", item(no=1))
    assert intervals("abc", item()) == ([[1, 2]], "present")
    assert intervals("abc", item("x")) == ([], "offset")
    assert intervals("abc", item(at=True)) == ([], "offset")
    assert intervals("x" * 100, item("x" * 97, 0)) == ([], "long")
    a = item()
    a["answers"] *= 2
    a["answers"].append({"text": "c", "answer_start": 2})
    assert intervals("abc", a) == ([[1, 2], [2, 3]], "present")


def test_width_never_clips():
    r = item(no=True)
    assert available("en", (1, 3, 4), "id", "ab" * 477, r)[0]
    assert available("en", (1, 3, 4), "id", "ab" * 477 + "x", r) == (None, "width")


def test_family_and_window():
    k = group("en", "Wind", "A long page.")
    assert k == group("en", "WIND ", "Another page.")
    assert partition(k) in ("train", "calibration")
    assert group("zh", "", "甲") != group("zh", "", "乙")
    check = guard_run({"question": {"whichone"}, "passage": {"a" * 47, "foo"}, "family": {k}})
    assert check("j", "a" * 46, "a") is None
    assert check("j", "c" + "a" * 47, "no") == "passage"
    assert check("j", "ok", "a" * 49) == "question_run"
    assert check("j", "foo", "zz") == "passage"
    assert check("j", "hi", "whichone") == "question"
    assert check(k, "hi", "zz") == "family"


def test_source_label_separation(monkeypatch, tmp_path):
    from . import sources

    monkeypatch.setattr(sources, "PRIVATE", tmp_path)
    dev, _ = available("zh", (1, 0, 0), "dev", "abc", item(no=True))
    dev["overlap"] = {}
    manifest = save([], [], [dev])

    def read(name):
        return next(load_rows(tmp_path / name, manifest[name]))

    assert set(read("dev.sources.gz")) == {"id", "group", "language", "question", "passage"}
    gold = read("dev.labels.gz")
    assert gold["absent"] and "question" not in gold
