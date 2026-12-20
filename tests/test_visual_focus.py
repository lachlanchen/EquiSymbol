import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_dialogue import ink, spot_ink
from radial.stream_folio import Glyph
from research.visual_focus import questions as q


def test_clean_and_anonymous():
    for damage in (0, 1, 6, 31):
        title = "源"
        text = "甲 " + title + " shows ？"
        printed, point = q.imprint(text, True, damage, 2)
        assert ink.visual_hash(
            ink.snapshot(text, serif=True, damage=damage)
        ) == ink.visual_hash(printed)
        assert 50 <= point[0] <= 85 and 35 <= point[1] <= 50
        anonymous = Glyph.from_image(Image.new("RGB", (81, 50), "black"))
        switched, c = q.imprint(text, True, damage, 2, anonymous)
        assert c == point and switched.size == printed.size
        assert np.any(spot_ink.sample(printed) != spot_ink.sample(switched))
        assert switched.convert("L").getpixel(tuple(map(round, c))) < 64


def test_wrap_and_null():
    text = "十" * 40
    p, xy = q.imprint(text, False, 3, 39, width=512)
    assert xy[1] > 100 and xy[0] < p.width
    assert q.imprint(text, False, 3, width=512)[1] is None
    with pytest.raises(ValueError):
        q.imprint("abc", False, 0, 3)
    with pytest.raises(ValueError):
        spot_ink.sample(Image.new("RGB", (1200, 128)))
    assert not np.any(spot_ink.sample(Image.new("RGBA", (45, 43), (0, 0, 0, 0))))
