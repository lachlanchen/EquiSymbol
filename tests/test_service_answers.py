from research.service_rows.grade import (
    geometry,
    right,
    available,
    label,
    evaluate,
    section,
)


def test_no_confusion_of_coverage_and_quotability():
    text = "1 A2"
    cuts = [[1, 1, 3, 5], None, [19, 1, 21, 3], [3, 1, 6, 4]]
    points, chosen = geometry(text, cuts, [0, 4])
    box = [0, 0, 8, 6]
    assert not right(chosen, box) and right(chosen[::2], box)
    record = available(text, points, box, "phone", "12")
    assert record["proposal"] and not record["continuous"]
    assert label("９９ -1 (2)", "phone") == "9912"
    assert label(" １２\nA", "address") == "12A"
    assert label("12a", "address") != "12A"


def test_right_number_in_wrong_cell():
    page = {
        "rows": [
            {"phone": {"text": "00", "box": [0, 0, 10, 9]}},
            {
                f: {"text": "00", "box": [0, 20, 10, 29]}
                for f in ("phone", "name", "address")
            },
        ]
    }
    task = dict(
        row=0, role="phone", view="screen", mode="quick", panel=0, index=0, lang="en"
    )
    info = dict(
        streams={"answer": "a"},
        output=dict(text="00", complete=True, status="shown", accepted=False),
        trace=dict(picture=dict(cuts=[[1, 21, 3, 23], [4, 21, 6, 23]]), bounds=[0, 2]),
        text=dict(input="00"),
    )
    out = evaluate(info, task, page, True)["counts"]
    assert out["correct"] and out["wrong_row"] and not out["located"]
    assert out["warning"] and not out["declined"]


def test_refusal_requires_explicit_status():
    task = dict(
        row=None,
        role="phone",
        view="screen",
        mode="answer",
        panel=1,
        index=15,
        lang="tc",
    )
    item = dict(
        streams={},
        output=dict(text="", complete=False, status="limit", accepted=None),
        trace=dict(picture=dict(cuts=[])),
        text=dict(input=""),
    )
    assert not evaluate(item, task, {}, False)["counts"]["refused"]
    item["output"]["status"] = "declined"
    res = evaluate(item, task, {}, False)
    assert res["counts"]["refused"] and not section([res])["eligible"]
