import pytest
from research.printed_address import source as s


def test_unique_word():
    q = dict(
        question_id=3,
        image_id="a",
        question="What word?",
        image_width=17,
        image_height=12,
        answers=["Ｔｈｅ"] * 4 + ["the"] * 2 + ["xyz"] * 4,
        set_name="val",
    )
    notes = {
        "imgs": {"a": dict(id="a", width=17, height=12, set="val")},
        "imgToAnns": {"a": ["1", "2"]},
        "anns": {
            str(k): dict(
                id=str(k),
                image_id="a",
                utf8_string=w,
                area=12.0,
                points=[-1.2, 0.2, 12.5, 0.2, 13.5, 10.0, 1.0, 11.2],
            )
            for k, w in [(1, " THE"), (2, ".")]
        },
    }
    key, v = s.filter_request(q, notes, "val", 0)
    assert key == "eligible" and v["box"] == [0, 0, 14, 12] and not v["narrow"]
    notes["anns"]["2"]["utf8_string"] = "the"
    assert s.filter_request(q, notes, "val", 0)[0] == "multiple"
    q["answers"] = ["the."] * 10
    assert s.filter_request(q, notes, "val", 0)[0] == "no_word"
    q["answers"] = ["a"] * 5 + ["b"] * 5
    assert s.filter_request(q, notes, "val", 0)[0] == "no_consensus"


def test_pairs_and_rotation():
    rows = [
        dict(rgb=r, print=p, ordinal=i, name=w, box=box)
        for i, (r, p, w, box) in enumerate(
            [
                ("k", "p", "a", [0, 0, 1, 4]),
                ("k", "q", "b", [0, 0, 1, 3]),
                ("x", "p", "z", [2, 2, 4, 4]),
                ("k", "m", "c", [2, 0, 4, 4]),
                ("v", "q", "w", [0, 0, 1, 4]),
            ]
        )
    ]
    assert s.pairs(rows) == [(0, 3)]
    assert s.donor(rows, 0) == 4 and s.donor(rows, 4) == 0
    with pytest.raises(ValueError):
        s.donor(rows[:2], 0)
    with pytest.raises(ValueError):
        s.data("reference", {})


def test_degenerate():
    assert s.rectangle([1, 1, 1, 2, 1, 4], (4, 4)) is None
    assert s.rectangle([1, 1, 2, 2, 3, 3], (5, 5)) is None
    assert s.rectangle([4, 5, 5, 5, 5, 8, 4, 8], (4, 4)) is None
