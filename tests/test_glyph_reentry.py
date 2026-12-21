from dataclasses import replace

import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_dialogue import glyph_query as g, reading
from research.glyph_reentry import source as data
from radial.stream_folio import Folio, Glyph


def test_character_hints_irrelevant():
    for v in ["MTR", "棉花", "0.8", "Picasso", "st. ángel", "No.4"]:
        q = reading.spelled(v)
        other = Folio(
            tuple(
                replace(k, text="X", method="injected", confidence=1.0) for k in q.cells
            )
        )
        np.testing.assert_array_equal(g.marks(q), g.marks(other))
        np.testing.assert_array_equal(g.marks(q), data.render(v))
    assert g.marks(reading.spelled("a")) is not None
    blank = Glyph.from_image(Image.new("RGBA", (48, 15), (0, 0, 0, 0)))
    assert g.marks(Folio((blank,))) is None


def test_letterbox_and_cut():
    x = np.zeros((32, 96), np.uint8)
    z, (u, v, w, h) = g.view(x)
    assert z.shape == (640, 640) and w == 640 and h == 213 and u == 0 and v == 213
    assert z[:v].min() == 127 and z[v : v + h].max() == 0
    assert g.word(x, [2, 3, 6, 8]).shape == (32, 128)
    with pytest.raises(ValueError):
        g.word(x, [2, 3, 2, 7])
    with pytest.raises(ValueError):
        g.view(x, 257)


def test_positive_polygons_only():
    from collections import Counter

    points = [3, 16, 5, 44, 8, 42, 10, 16]
    ans = [
        dict(id=i, image_id=3, utf8_string=word, area=value, points=points)
        for i, (word, value) in enumerate([("A", 2), ("a", 0), (".", 10), ("¥", 5)])
    ]
    counter = Counter()
    records = list(
        data.boxes(
            {"anns": ans, "imgToAnns": {3: [0, 1, 2, 3]}}, 3, [200, 148], counter
        )
    )
    assert [x["name"] for x in records] == ["a", "¥"]
    assert counter == dict(invalid=1, unreadable=1)
