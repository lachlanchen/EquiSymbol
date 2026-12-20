import numpy as np
import pytest
from PIL import Image
from research.open_inscription import collect as r, grade, replay


def test_separate_heading_stop_and_evidence():
    marks = ["a", "b", "c"]
    good = dict(
        status="opened",
        title="川",
        complete=True,
        answer=dict(marks=marks, stop="stop", packet="bytes"),
    )
    case = dict(png="x", pair=0, lang="en", side=1)
    ref = dict(png="x", title="川", location=[10, 6], source="key", marks=marks)
    states = {
        name: dict(point=dict(x=10, y=6, accepted=True), match=None)
        for name in ["print", "expanded"]
    }
    row = dict(
        png="x",
        focus=states,
        arms=dict(
            generated=dict(good, title="甲", status="title_absent", answer=None),
            print=dict(good, answer=dict(good["answer"], stop="cap")),
            expanded=good,
            provided=dict(good, answer=dict(good["answer"], marks=marks[::-1])),
        ),
    )
    report = grade.compare(case, row, ref)
    assert report["located"] and [report["arms"][k]["success"] for k in r.ARMS] == [
        False,
        False,
        True,
        False,
    ]
    metric = grade.stats([report, dict(report, side=0)], np.zeros((100, 1), dtype=int))
    assert (
        metric["delta"]["print"]["ci"] == [1.0, 1.0]
        and metric["counts"]["expanded"]["both"] == 1
    )
    with pytest.raises(ValueError):
        grade.compare(case, row, dict(ref, png="foreign"))


def test_absent_subject():
    im = Image.new("RGB", (320, 210), "white")

    class Locator:
        def read(self, image, identify):
            assert not identify and image is im
            return r.subject.Point(None, None, None, None)

    assert all(
        p.title is None
        for p in r.observe(Locator(), {"a": None, "b": None}, im).values()
    )


def test_replay_has_no_answers():
    assert not any(
        x in replay.seal.__code__.co_names for x in ("grade", "score", "stats")
    )
