from io import BytesIO
import numpy as np
from PIL import Image
import pytest

from research.local_lessons import study as s, prepare, grade
from research.local_lessons.seal import replay
from equisymbol.visual_dialogue import surface, reading_edition
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon


def test_cells():
    assert prepare.symbols(r"a\nb\\c\pd") == "a\nb\\c|d"
    with pytest.raises(ValueError):
        prepare.symbols(r"a\rb")
    img = prepare.render(
        [
            ["Year", "City", "Winner"],
            ["2018", "Saint-Paul", "Lee"],
            ["2019", "Reno", "Hall"],
        ]
    )
    copy = prepare.render(
        [
            ["Year", "City", "Winner"],
            ["2018", "Saint-Paul", "Hall"],
            ["2019", "Reno", "Lee"],
        ]
    )
    assert img != copy
    with Image.open(BytesIO(img)) as im:
        assert im.width > 100 and im.height > 100 and im.mode == "RGB"
    with pytest.raises(ValueError):
        prepare.render([["A", "B"], ["2018", "z" * 3000]])
    with pytest.raises(ValueError):
        prepare.cell("word\0")


def test_schedule():
    data = [
        dict(
            png=h,
            donor=d,
            ordinal=i,
            questions=[dict(id=v, question=v) for v in ("a", "b")],
        )
        for i, (h, d) in enumerate((("123", "456"), ("456", "123")))
    ]
    items = list(s.askall(data))
    assert len(items) == 16 and len({key for key, _, __ in items}) == 16
    for (n, q, k), _, img in items:
        assert img == data[n]["donor" if k == "exchanged" else "png"]
    data[1]["donor"] = "456"
    with pytest.raises(AssertionError):
        list(s.askall(data))


def test_groups():
    a = np.zeros((71, 2, 4), dtype=np.int64)
    a[:, 0, 2] = 1
    assert grade.compare(a)["improved"]
    a[:, 1, 1] = 1
    result = grade.compare(a)
    assert result["pair"]["correct"]["local"] == 0
    assert result["answer"]["paired"]["plane"]["interval"] == [0.0, 0.0]
    assert not result["improved"]


@pytest.mark.parametrize("words,close", [("Lake", True), ("m", False)])
def test_replay(words, close):
    pen = surface.Surface()
    a = pen.index.joint.alphabet
    for c in (
        list(a.encode(words)) + [pen.index.stops[-1]]
        if close
        else list(a.encode(words)) * 48
    ):
        v = np.zeros(surface.SIZE, dtype=np.float32)
        v[c] = 1
        pen.step(v)
    ans = pen.finish()
    png, boxes = reading_edition.printed(ans.displayed)
    d = dict(
        stopped=ans.stop,
        text=ans.text,
        complete=ans.complete,
        positions=len(ans.displayed.ink),
        boxes=boxes,
        answer=ans.record(),
    )
    lead = Carrier.make(lexicon(), ans.raw)
    files = {
        "answer.eqg": ans.displayed.payload,
        "answer.png": png,
        "decisions.eqg": lead.payload,
    }
    assert replay(d, files) == len(ans.feedback)
    with pytest.raises(AssertionError):
        replay(d, dict(files, **{"answer.png": png[:-5]}))
