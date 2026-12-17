"""A mark can be found and still returned with a missing stroke."""

import numpy as np
from PIL import Image

from radial.stream_folio import Glyph, Folio
from research.answer_transfer.printer import Position
from research.visual_evidence.grade import Marks
from . import grade as g, sources as s, emit as e


def test_margins_and_mass():
    shape = np.array([[0, 10, 0], [250, 250, 250], [0, 225, 0]], np.uint8)
    a = Position(2, 2, shape, (3, 3))
    b = Position(9, 2, shape, (10, 3))
    im = np.full((8, 15), 255, np.uint8)
    im[2:5, 2:5] = im[2:5, 9:12] = 255 - shape
    page = Image.fromarray(im)
    fields = [[1, 0, 6, 6], [2, 2, 5, 5], [2, 3, 5, 5], [9, 2, 12, 5], [0, 2, 10, 6]]
    candidates = g.candidates(page, a, np.array(fields))
    assert candidates == [0, 1]
    marks = Marks([a, b], page.size)
    assert marks.covered([fields[2]]) == {0}
    for i, f in enumerate(fields):
        stream = Folio((Glyph.from_image(page.crop(f)),))
        assert g.covers(stream.cells[0], f, a) == (i in candidates)
        d = dict(start=i, stop=i + 1, probability=0.1, evidence="", working="", spelling=None, holes=[0])
        result = g.score(d, marks, page, fields, [{0}], candidates, lambda key: stream, 0)
        assert result["exact"] == (i in candidates)
        if i == 2:
            assert result["located"]


def test_unique_answer_even_when_overlapping():
    doc = dict(id="test", key="en-news", passage="banana tree", questions=["fruit", "plant"])
    label = dict(id=doc["id"], key=doc["key"], targets=[[[1, 4], [0, 6]], [[7, 11]]])
    assert s.pair(doc, label) == [[0, 6], [7, 11]]
    doc["questions"][0] = "Is it banana?"
    assert s.pair(doc, label) is None


def test_no_four_way_success_for_same_box():
    rows = []
    for arm in e.ARMS:
        for i in range(64):
            for model in s.MODES:
                for q in range(2):
                    conditioned = arm in ("bound", "forecast")
                    ok = model != "plain" and (conditioned or q == 0)

                    def result(value):
                        return dict(
                            failed=False, located=True, exact=value, changed=False, transcribed=False
                        )

                    rows.append(
                        dict(
                            i=i,
                            q=q,
                            mode=model,
                            arm=arm,
                            asked=result(ok),
                            erased=result(ok and q == 0),
                            possible=True,
                            transcribed=False,
                        )
                    )
    z = g.panel(rows, g.SEEDS["en"])
    assert z["strong"] and z["predictive"]
    assert z["models"]["posterior"]["asked"]["joint"] == 0
    assert z["models"]["posterior"]["asked"]["exact"] == 128
    assert z["forecast_minus"]["posterior"]["interval"] == [1.0, 1.0]
