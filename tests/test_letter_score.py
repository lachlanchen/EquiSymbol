"""Whole readings, exact locations, opaque marks and paired two-face comparisons."""

import pytest
from research.letter_parts import grade as g
from itertools import product


def test_marks():
    x = g.edits("óüàảếợ", "óuàảe")
    assert (x["given"], x["same"], x["edits"]) == (6, 3, 3)
    assert x["lost_ợ"] == 1
    y = g.edits("óü", "aóüb")
    assert y["inserted"] == 2 and y["same"] == 2 and y["chars"] == 2
    assert g.edits("ế", "e\u0302\u0301")["perfect"]
    assert g.edits("abc", None)["edits"] == 3


def test_location():
    page = "Hà Nội met Hà Nội."
    pts = [(i + 0.5, 3) if v != " " else None for i, v in enumerate(page)]
    a = g.intersection(page, "Hà Nội", pts, [[1, 0, 6, 4]])
    assert a["possible"] == 2 and a["iou"] == 0.8
    b = g.intersection(page, "Hà Nội", pts, [[11, 0, 13, 4], None, [14, 0, 17, 4]])
    assert b["possible"] == 2 and b["iou"] == 1.0
    c = g.intersection(page, "Hà Nội", pts, [[0, 0, 2, 4], [14, 0, 17, 4]])
    assert c["iou"] < 0.5
    assert g.intersection(page, "never", pts, [])["possible"] == 0
    assert g.intersection("abc", "b", [None, None, None], [])["possible"] == 0


def test_grades():
    page = "p ü"
    x = dict(
        mode="parts",
        missing=None,
        reply=dict(
            text="ü",
            stop="eos",
            status="answer",
            matches=1,
            packet="hash",
            interval=[2, 3],
        ),
    )
    pts = [(0.5, 1), None, (2.5, 1)]
    shifted = [[0, 0, 1, 2], None, [1, 0, 2, 2]]
    result, detail = g.language(x, ["ü"], page, page, pts, shifted)
    assert result["exact"] and not result["located"] and not detail["iou"]
    assert not g.language(x, ["Ü"], page, page)[0]["exact"]
    x["reply"].update(stop="limit", status="limit")
    result, _ = g.language(x, ["ü"], page, page)
    assert result["capped"] and not result["exact"]
    assert result["f1"] == 1
    x.update(reply=None, missing="input")
    assert g.language(x, ["ü"], page, None)[0]["failed"]


def test_decision():
    def case(i, mode, face):
        text = "aü"
        passable = mode in ("parts", "typed")
        prop = text if passable else "au"
        pair = g.edits(text, prop)
        return dict(
            title=str(i),
            rank=str(i),
            held=True,
            face=face,
            mode=mode,
            camera=dict(q=pair, p=pair) if mode in g.CAMERAS else None,
            qa=dict(
                exact=int(passable), located=int(passable), total=1, f1=float(passable)
            ),
        )

    held = [
        case(i, mode, face)
        for i, mode, face in product(range(64), g.replies.WRITTEN, g.FACES)
    ]
    held.extend(case(i, "typed", "") for i in range(64))
    info = g.summary(held)
    assert info["comparisons"]["edit_reduction"]["low"] == 50.0
    assert info["changes"]["exact"] == dict(gain=128, loss=0)
    report = {k: info for k in ("de", "es", "vi")}
    assert all(g.decide(report).values())
    report["es"] = dict(tests=dict(info["tests"], half=False))
    assert not g.decide(report)["application"] and g.decide(report)["answer"]
    with pytest.raises(ValueError):
        g.decide(dict(en=info))
    with pytest.raises(AssertionError):
        g.summary(held[1:])
