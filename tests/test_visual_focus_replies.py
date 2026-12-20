from types import SimpleNamespace as NS
from zipfile import ZipFile
import pytest
from research.visual_focus import replies as r, check, grade
from equisymbol.visual_dialogue import fovea as f, shape_names as s, subject


def test_change_address_is_binding():
    a = NS(complete=True, text="水")
    b = NS(complete=True, text="木")
    found = (object(), "opened")
    assert r.choice(None, a, found) == (a, found, False)
    assert r.choice(b, a, found) == (b, None, True)
    assert r.choice(a, a, found) == (a, None, False)


def test_label_address_and_ink(tmp_path):
    row = dict(
        title="我",
        pool="sign",
        rank="e" * 64,
        extra="Mandarin",
        targets=["oracle", "bronze"],
    )
    q = list(r.phrasing.questions(row, True))[2]
    slot = r.slot(row, q)
    im, pt = r.questions.imprint(q["text"], True, 7, slot)
    x, y = pt
    w = f.Where(x, y, 0.8, 0.75)
    box, crop = f.extract(im, x, y)
    point = subject.Point(w, box, crop, None)
    assert point.title is None and point.stream.cells == (crop,)
    seen = set()
    with ZipFile(tmp_path / "image.zip", "x") as z:
        mark = r.store_focus(z, seen, point)
    with ZipFile(tmp_path / "image.zip") as z:
        items = set()
        assert check.spot(im, mark, z, items, None).record() == point.record()
        assert items == seen
        with pytest.raises(AssertionError):
            check.spot(im, {**mark, "box": [1, 2, 3, 4]}, z, set(), None)
    head = subject.Point(
        w, box, crop, s.Reading("我", 0.96, 0.61, True, round(x), round(y), 20)
    ).title
    assert (
        head.complete
        and head.text == "我"
        and head.raw.cells == (crop,)
        and head.stop == "address"
    )


def test_success_needs_correct_page_and_stop():
    q = dict(marks=["x", "z"])
    key = dict(title="水", catalogue="水", images={"clear": "image"})
    resp = dict(
        generated=dict(record=dict(text="木", valid=True)),
        focus=dict(match=dict(title="水")),
        reused=False,
        arms={
            k: dict(
                input=dict(rgb="image"),
                status="opened",
                answer=dict(marks=["x", "z"], stop="stop"),
            )
            for k in r.ARMS
        },
    )
    assert grade.decision(key, q, resp, "point")["complete"]
    assert not grade.decision(key, q, resp, "generated")["complete"]
    resp["arms"]["point"]["answer"]["stop"] = "cap"
    assert not grade.decision(key, q, resp, "point")["complete"]


def test_group_draws():
    row = dict(
        turns=[dict(arms={a: dict(complete=bool(i)) for i, a in enumerate(r.ARMS)})] * 4
    )
    assert grade.paired([row] * 5)["low"] == 1.0
    rec = {
        "both": {"requests": 10, "arms": {"point": dict(verbatim=8, complete=8)}},
        "change": {"low": 0.1},
    }
    other = {"change": {"low": -0.05}}
    assert all(grade.check(dict(sign=rec, word=other)).values())
    rec["change"]["low"] = 0.0
    assert not grade.check(dict(sign=rec, word=other))["gain"]
