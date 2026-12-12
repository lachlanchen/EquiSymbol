from dataclasses import replace
import numpy as np
import pytest
from PIL import Image, ImageDraw

from radial.stream_folio import Glyph, Folio
from radial.stream_caption import Caption
from radial.stream_print_label import PrintReading
from radial.stream_agreement import vector, project, Agreement


def test_scores_ignore_codepoints():
    im = Image.new("L", (24, 72), "white")
    ImageDraw.Draw(im).rectangle((3, 3, 15, 55), 0)
    boxes = [(3, 3, 16, 21), (3, 32, 16, 57)]
    cells = tuple(Glyph.from_image(im.crop(box), box=box, suggested=c) for box, c in zip(boxes, "AC"))
    r = PrintReading(
        0,
        "A",
        "whole",
        Caption(0, None, "A", 0.8),
        Glyph.from_image(im),
        Folio(cells),
        (0.99, 0.9),
        (1.0, 0.905),
        (4, 8),
    )
    votes = [[("A", 0.45, 4), ("C", 0.76, 4)], [("C", 0.3, 8), ("C", 0.66, 4)]]
    vec, stable = vector(r, votes)
    assert len(vec) == 69 and stable
    rename = replace(
        r,
        index=21,
        letters=Folio(tuple(replace(c, suggested="册" if k else "甲") for k, c in enumerate(cells))),
    )
    ids = [[("甲" if a == "A" else "册", b, c) for a, b, c in v] for v in votes]
    assert np.array_equal(vec, vector(rename, ids)[0])
    with pytest.raises(ValueError):
        vector(r, [votes[0], []])
    model = Agreement(None, [np.zeros(69), np.ones(69), np.zeros(69)], 0.7)
    assert model.probabilities(vec) == 0.5


def test_replacement_requires_visual_agreement():
    assert project("AU", "AX", 0.99, False, 0.97) == ("AU", "whole")
    assert project("AU", "AX", 0.99, True, 0.97) == ("AX", "verified")
    assert project(None, "AX", 0.99, False, 0.97) == ("AX", "verified")
    assert project(None, "AX", 0.77, True, 0.97) == (None, "unread")
