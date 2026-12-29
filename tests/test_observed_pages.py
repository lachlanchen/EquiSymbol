from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image
from equisymbol.visual_dialogue import print_run
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from equisymbol.visible_reply import Carrier
from research.observed_pages import client, result, study as s


def record():
    return dict(complete=True, answer=" Ａ 1\n9 ", marks=3)


def test_stop_required():
    row = record()
    assert result.grade(row, ["A", "a19"]) == (1, 1)
    assert result.grade(row, ["a-19"]) == (0, 0.75)
    for changes in (dict(answer=None), dict(marks=0), dict(complete=False)):
        assert result.grade(row | changes, ["a19"]) == (0, 0.0)
    assert result.grade(row, []) == (0, 0.0)
    assert result.grade(row | dict(answer=""), [" "]) == (0, 0.0)


def test_order():
    roster = [
        dict(
            index=i,
            id=i + 100,
            dataset="source",
            question=str(i),
            source=str(100 + i),
            donor=(i + 1) % 3,
        )
        for i in range(3)
    ]
    plan = list(s.plan(roster))
    assert [x["serial"] for x in plan] == list(range(36))
    for r in plan:
        j = r["index"] + int(r["side"] == "displaced")
        assert r["owner"] == j % 3 and r["source"] == str(100 + j % 3)
        assert r["question"] == str(r["index"])
    for i in range(3):
        assert len({(r["mode"], r["side"]) for r in plan if r["index"] == i}) == 12


def test_draws():
    a = result.draws([list(range(3)), [20, 21, 22, 23]], 250)
    assert a.shape == (250, 7)
    assert np.all((a[:, 0] + 1) % 3 == a[:, 1])
    for j in (3, 5):
        assert np.all((a[:, j] + 1) % 4 == a[:, j + 1] - 20)


def test_pixels():
    marks = Folio((Glyph.from_image(Image.new("RGB", (24, 13), "blue")),))
    sheet, boxes = print_run.proof(marks)
    tape = Carrier.make(lexicon(), marks).payload
    assert client.confirm(png(sheet), tape, boxes) == 1
    with pytest.raises(ArithmeticError):
        client.confirm(png(Image.new("RGB", sheet.size, "red")), tape, boxes)


def test_rejection():
    import ilm_client

    def fail(*args, **kwargs):
        raise ilm_client.ReadingError("Local reader: input")

    def closed(*args, **kwargs):
        raise ilm_client.ReadingError("No local reader")

    req = dict(mode="quote", question=s.c.digest("q"), source=s.c.digest(b"photo"))
    x = client.collect(NS(ask=fail), req, "q", b"photo")
    assert x["stop"] == "rejected" and x["error"] == "input"
    with pytest.raises(ilm_client.ReadingError):
        client.collect(NS(ask=closed), req, "q", b"photo")
