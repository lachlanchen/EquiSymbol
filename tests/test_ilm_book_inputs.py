import numpy as np
import pytest
from PIL import Image
from radial.ilm.ink import measure, bands, MAX_SPAN, SIZE, key, lift, spans, best_span
from radial.stream_folio import Glyph, Folio
from radial.ilm.language import Input


def test_protected_colour():
    a = Glyph.from_image(Image.new("RGBA", (15, 45), (0, 0, 0, 0)))
    b = Glyph.from_image(Image.new("RGBA", (15, 45), (255, 255, 255, 255)))
    assert not measure(a).any() and not measure(b).any()
    assert a.digest != b.digest
    tape = Input().stream(Folio((a, b)))
    assert lift(tape, 0, 1).visual.cells == (a,)
    assert lift(tape, 1, 1).visual.cells == (b,)
    assert lift(tape, 0, 2).projection.text is None
    assert key((a, b))[:, -2:].tolist() == [[0, 16], [16, 0]]
    c = Glyph.from_image(Image.new("RGB", (8, 4), "black"))
    assert measure(c)[0] == 255
    with pytest.raises(ValueError):
        bands(np.zeros((2, SIZE)), [3, 2])


def test_interval_oracle():
    boxes = [[0, 0, 10, 10], [10, 0, 20, 10], [20, 0, 30, 10], [0, 10, 20, 20]]
    table, valid = spans(boxes, [1, 1, 1, 2])
    assert valid.sum() == 7 and table.shape == (4, 32, 4)
    assert best_span((table, valid), (11, 0, 30, 9)) == MAX_SPAN + 1
    assert best_span((table, valid), (0, 10, 19, 20)) == 3 * MAX_SPAN
    assert best_span((table, valid), (0, 25, 22, 35)) == -1
    assert best_span((table, valid), (0, 0, 2, 9)) == -1
