"""No evaluation questions or training corpora are required."""

from collections import Counter

import numpy as np
import pytest

from research.direct_questions import check, course, panel, grade, plain
from research.direct_questions import study as s


def make(k, kind="entity", zh=None):
    return dict(
        example_id=k,
        queries=dict(en=f"Which item {k}?", zh_cn=zh or f"第{k}个", zh_tw=f"第{k}個"),
        answers={"en": [{"type": kind}]},
    )


def test_old_questions_and_same_variant_never_reenter():
    records = [
        make(1),
        make(2, zh="第１个？"),
        make(3),
        make(4),
        make(5, kind="unanswerable"),
    ]
    source = panel.identifier("第1个")
    for order in [records, list(reversed(records))]:
        rows, discard, count = panel.select(order, {1}, {source}, 2)
        assert {x["id"] for x in rows} == {3, 4}
        assert discard["ids"] == ["1", "2", "3", "4", "5"]
        assert panel.identifier("Which item 5?") in discard["sources"]
        assert count["groups"] == 2 and len(rows) == 6
    with pytest.raises(ValueError):
        panel.select([make(1), make(1)], set(), set(), 2)


def test_only_training_spans_and_unique_questions():
    rows = [
        (7, "aa", "first", [("aa", 0, 2)]),
        (8, "bb", "where?", [("bb", 0, 2)]),
        (9, "cc", "third", [("c", 3, 4)]),
        (10, "abc", "valid", [("c", 0, 1), ("b", 1, 2), ("b", 1, 2)]),
    ]
    log = Counter()
    output = list(
        course.candidates("source", rows, {"7"}, {panel.identifier("Where")}, log)
    )
    assert len(output) == 1 and output[0][-2:] == (["b"], "10")
    assert log["matched"] == 2 and log["incorrect_span"] == 2


def test_shuffling_shape_and_width():
    ix = np.array([[0, 0, i + 1, 2, 2, 0] for i in range(400)])
    order, shape = course.schedule(dict(ask=ix))
    assert max(shape[:, 0] * shape[:, 1]) <= 2048
    np.testing.assert_array_equal(
        np.sort(order.reshape(2, -1), axis=1), np.tile(np.arange(400), (2, 1))
    )
    with pytest.raises(ValueError):
        course.schedule({"ask": ix}, cap=100)


def test_no_text_completion_from_padding():
    assert plain.stopped([9, 22, 151645, 151643]) == ([9, 22], "eos", 151645)
    assert plain.stopped([9] * 128)[1:] == ("limit", None)
    with pytest.raises(AssertionError):
        plain.stopped([9, 151645, 22])
    with pytest.raises(ValueError):
        plain.stopped([9])


@pytest.mark.parametrize(
    "output,stop",
    [
        ("４２", True),
        ("42 and 2", True),
        ("42", False),
        ("葡萄牙。", True),
        ("É", True),
        ("", False),
    ],
)
def test_zero_credit_for_cap_and_recount(output, stop):
    aliases = grade.method.accepted([{"text": "42", "aliases": ["葡萄牙", "e\u0301"]}])
    independent = check.recount(output, stop, aliases)
    a = grade.method.match(output, stop, aliases)
    assert independent == (a["whole"], a["occurrence"], a["f1"])
    if not stop:
        assert sum(independent) == 0


def test_repeated_languages_resample_together():
    source = []
    ref = {}
    answers = {}
    for idx in range(s.GROUPS):
        for lang in s.LANGS:
            key = f"{lang}/{idx}"
            source.append(dict(key=key, group=idx, language=lang))
            ref[idx, lang] = {(str(idx),)}
            for a in grade.ARMS:
                for view in ("typed", "picture"):
                    wrong = idx < 128 and a == "frozen"
                    answers[key, a, view] = dict(
                        stop="limit" if wrong else "eos", text=str(idx)
                    )
    rows = list(grade.score(source, answers, ref))
    new, criteria = grade.summary(rows)
    small = new["en"]["typed"]["paired"]["trained_frozen"]
    large = new["all"]["typed"]["paired"]["trained_frozen"]
    assert large["low"] == small["low"] and small["high"] == large["high"]
    assert all(criteria.values()) and len(criteria) == 10
    table = {(a["group"], a["lang"], a["arm"], a["view"]): a for a in rows}
    accepted, error, n = check.intervals(table, new)
    assert accepted and error < 1e-12 and n == 60
