from PIL import Image
import pytest
import numpy as np
from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue import caption_view as layer, volume
from research.quoted_labels import grade, recount, study as s


def source():
    def slot(i):
        mark = Glyph.from_image(Image.new("RGB", (17 + i, 25 + i), (1, 3, 11 + i)))
        return volume.Slot(str(i), ("bronze", "seal")[i], mark, ())

    return volume.Table("Tree", (slot(0), slot(1)))


def test_order_repeated_and_mask():
    t = source()
    f = Folio(tuple(t.rows[i].ink for i in (1, 0, 1)))
    v = layer.render(t, f)
    v.verify(f)
    assert v.paper.tobytes() != v.blank.tobytes()
    assert v.paper.crop(v.captions[2]).tobytes() == volume.strip("seal", 380).tobytes()
    assert (
        v.paper.crop(v.marks[1]).tobytes()
        == t.rows[0].ink.original().convert("RGB").tobytes()
    )
    v.blank.putpixel((0, 0), (100, 100, 100))
    with pytest.raises(ValueError):
        v.verify(f)


def test_missing():
    t = source()
    empty = layer.render(t, Folio(()))
    assert empty.paper.tobytes() == empty.blank.tobytes()
    with pytest.raises(ValueError):
        layer.render(t, Folio((Glyph.from_image(Image.new("RGB", (8, 9), "black")),)))


def test_recount():
    r = np.random.default_rng(61)
    for _ in range(3):
        v = r.integers(-1, 2, size=16)
        fresh = grade.interval(v.reshape(8, 2).sum(1).tolist())
        assert np.allclose(recount.interval(v), [fresh["lower"], fresh["upper"]])
    assert not grade.assess({"grade": "whole-yes"}, True, False)["prose"]
    assert grade.assess({"grade": "partial-yes"}, False, True)["prose"]
    assert not grade.assess({"grade": "whole-yes"}, False, True)["whole"]
    assert len(s.ARMS) == 3
