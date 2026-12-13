"""Original unlabelled images survive cuts and the mixed interchange path."""

from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
from radial.stream_exchange import loads, dumps
from radial.stream_folio import Folio
from radial.stream_entry_pixels import (
    typeset,
    compose,
    input_image,
    normalize,
    photo,
    mosaic,
    Region,
    canvas,
    cut,
    band,
)
from radial.stream_sign_readings import native


@pytest.fixture(scope="module")
def joint():
    return native()


def test_folio_on_both_sides(joint):
    signs = typeset("signs", separated=True)
    poisoned = Folio(tuple(replace(x, text="三", suggested="字", confidence=0.99) for x in signs.cells))
    assert compose(signs).tobytes() == compose(poisoned).tobytes()
    wire = dumps(joint.encode(poisoned))
    assert joint.read(loads(wire, joint)).objects
    assert np.array_equal(normalize(input_image(wire, joint)), normalize(compose(signs)))
    with pytest.raises(ValueError):
        input_image(wire)
    assert not np.array_equal(normalize(input_image("signs")), normalize(input_image(photo("signs"))))


def test_source_region_includes_whitespace_and_transparency(joint):
    img = Image.new("RGBA", (510, 153), (224, 219, 201, 255))
    img.paste(typeset("source"), (20, 10))
    for x in range(100):
        img.putpixel((110 + x, 54 + x // 2), (x, 1, 2, 0))
    box = (13, 15, 490, 126)
    selected = Region.select(img, box)
    assert len(selected.cells) > 1
    assert selected.image().tobytes() == img.crop(box).tobytes()
    back = joint.read(loads(selected.exchange(joint), joint)).cells
    assert mosaic(back, selected.boxes, selected.size).tobytes() == img.crop(box).tobytes()
    with pytest.raises(ValueError):
        mosaic(back, selected.boxes[:-1] + (selected.boxes[-2],), selected.size)


@pytest.mark.parametrize("color", ["white", "black"])
def test_preserve_blank(color):
    img = Image.new("RGBA", (444, 810), color)
    assert canvas(img).shape == (1024, 640)
    region = Region.select(img, cut(img, [0, 0, 1, 1]))
    assert len(region.cells) == 1 and region.image().tobytes() == img.tobytes()
    assert normalize(band(img, [0.1, 0.3, 0.25, 0.34])).sum() == 0


def test_reject_overflow():
    with pytest.raises(ValueError):
        typeset("not a word")
    with pytest.raises(ValueError):
        compose(Folio(()))
    with pytest.raises(ValueError):
        Region.select(Image.new("L", (5, 6)), (0, 0, 8, 8))
