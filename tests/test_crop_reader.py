"""Tests for a pictured quotation and the transport boundary."""

from unittest.mock import Mock
import pytest
from PIL import Image
import torch

from equisymbol.document_eye import crop, room, pages
from radial.stream_folio import png, Glyph


def engine():
    reader = object.__new__(crop.Reader)
    reader.base = Mock()
    reader.optics = Mock()
    reader.model = Mock()
    return reader


def test_activation():
    assert room.options(["--camera"]).highlight
    assert room.options(["--cpu", "--camera"]).camera
    assert not room.options(["--workspace"]).camera


@pytest.mark.parametrize("value", ["书", [1], pages.MAGIC + b"example"])
def test_non_picture_transport(value):
    reader = engine()
    assert reader(value, "what") is reader.base.return_value
    reader.base.assert_called_once_with(value, "what")
    reader.optics.see.assert_not_called()


def test_corrupt_model():
    with pytest.raises(ValueError, match="Wrong"):
        crop.install(None, b"invalid")


class Observed:
    def __init__(self, boxes):
        self.boxes = boxes
        self.vectors = torch.rand(len(boxes), 3)

    def __len__(self):
        return len(self.boxes)


def test_original_pixels():
    reader = engine()
    im = Image.new("RGB", (52, 45), "white")
    im.putpixel((14, 7), (12, 43, 54))
    data = Observed([(3, 2, 18, 22), (20, 2, 33, 22)])
    reader.optics.see.return_value = data
    got = reader.scan(crop.leaf.surface(crop.picture(png(im)), True))
    assert got.tape.cells[0] == Glyph.from_image(im.crop(data.boxes[0]))
    assert got.vectors is data.vectors
    assert got.boxes == tuple(data.boxes)
    for n in (0, 129):
        reader.optics.see.return_value = Observed([(0, 0, 1, 1)] * n)
        with pytest.raises(ValueError, match="marks"):
            reader.scan(crop.leaf.surface(im, True), True)
