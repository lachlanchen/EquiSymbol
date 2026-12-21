import pytest
from research.read_history import grade, recount, emit, seal


def test_labels_and_line_order():
    controls = dict(reverse=False)
    d = {
        "trials": [
            dict(logits=[i, 2], difference=(i - 2) * (-1) ** j)
            for j, i in enumerate([1, 0, 6, 5])
        ]
    }
    d.update(single=True, mean=0.5, reverse=False)
    seal.ordering(d)
    assert emit.methods(controls, d) == dict(local=False, single=True, cross=False)
    assert emit.methods(controls, d) == recount.directions(
        dict(order=d, local={"probabilities": [0.2, 0.6, 0.2]})
    )
    d["trials"][2]["difference"] = 3
    with pytest.raises(AssertionError):
        seal.ordering(d)


def cohorts():
    frame = []
    for i in range(32):
        for name in grade.STRATA:
            d = dict(
                group=name,
                reverse=name.endswith("end"),
                language=name[:2],
                present=True,
                mixed=False,
                signs=[False] * 4,
                ordinal=i,
                form=i % 8,
            )
            for key in grade.s.METHODS:
                good = (
                    i % 3 == 0
                    if key == "single"
                    else i % 7 == 0
                    if key == "local"
                    else True
                )
                d[key] = dict(
                    complete=good,
                    direction=good,
                    heading=True,
                    named_missing=False,
                    false_picture=False,
                )
            frame.append(d)
    return frame


def test_two_resampling_units():
    x = cohorts()
    report = grade.decisions(x, 1200449)
    assert report["vs_local"]["passed"] and report["vs_single"]["passed"]
    assert recount.verify(x, report, 1200449) == 6
    report["paired"]["form"]["comparisons"]["cross-local"]["high"] = 0
    with pytest.raises(AssertionError):
        recount.verify(x, report, 1200449)


def test_new_frame_can_never_rescue_wrong_title(monkeypatch):
    monkeypatch.setattr(grade.s.ink, "snapshot", lambda *a, **k: None)
    monkeypatch.setattr(grade.s.ink, "visual_hash", lambda x: "a")
    q = dict(
        id="1",
        ordinal=0,
        form=0,
        language="zh",
        reverse=True,
        present=True,
        wording="*",
        title="房",
        serif=False,
        damage=0,
        captioned="c",
    )

    def pp(name, ab):
        return dict(
            name=name,
            status="opened",
            reply=dict(marks=list(ab), stop="stop", sheet="c"),
        )

    record = dict(
        id="1",
        name="户",
        rgb="a",
        order=dict(trials=[dict(difference=1)] * 4),
        pages=[pp("户", "12"), pp("户", "21")],
        methods=dict(local=False, single=False, cross=True),
    )
    s = grade.score(record, q, ["1", "2"])
    assert s["cross"]["direction"] and not s["cross"]["complete"]
    record.update(name="房", pages=[pp("房", "12"), pp("房", "21")])
    s = grade.score(record, q, ["1", "2"])
    assert s["cross"]["complete"] and not s["local"]["complete"]
    q.update(present=False, title="门")
    assert grade.score(record, q, [])["cross"]["false_picture"]
