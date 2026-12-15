"""Integrate learned matching, one-page lookup, and exact return to input ink."""

from io import BytesIO
import pytest
from PIL import Image, ImageFont, ImageDraw
from equisymbol.optics import Exposure, OpticalInput, press, Gate
from equisymbol.library import library
from radial.ilm.paper import BookInput


def test_untied_and_ambiguous():
    layer = BookInput("trained")
    assert len(press()) == 28533
    one = layer.stream("X")
    a = OpticalInput(one)
    sample = layer.stream("Z X")
    e = a.read(sample)
    assert e.original is sample and e.working.cells == layer.stream("X X").cells
    assert e.working.doc.readings == (None,) * 3
    b = OpticalInput(layer.stream("XX"))
    refused = b.read(sample)
    assert refused.working.cells == sample.cells and refused.alignment.hits[0].gap == 0
    assert a.read(sample, gate=Gate(2, 1)).working.cells == sample.cells
    with pytest.raises(TypeError):
        Exposure(e.alignment, None)


def test_reference_on_parallel_stream():
    layer = BookInput("trained")
    cam = OpticalInput(layer.stream("A"))
    e = cam.read(layer.stream("xyz"))
    calls = []
    shelf = library(lambda title: calls.append(title))
    selected = e.visit(shelf)
    r = selected.reference
    original = e.restore(r)
    assert len(calls) == 1 and calls[0] == r.title
    assert not selected.entry and original.visual != r.title
    assert original.visual.cells == e.original.cells[r.address.left : r.address.right]
    raw = e.visit(shelf, original=True).reference
    assert len(calls) == 2 and e.restore(raw).visual == raw.title
    with pytest.raises(ValueError):
        cam.read("p").restore(r)


def test_uncut_illustration():
    im = Image.new("L", (330, 88), 255)
    draw = ImageDraw.Draw(im)
    draw.text((16, 12), "VISUAL", font=ImageFont.truetype("DejaVuSans.ttf", 48), fill=12)
    png = BytesIO()
    im.save(png, "PNG")
    layer = BookInput("trained")
    e = OpticalInput(layer.stream("VISUAL")).read(png.getvalue())
    assert e.original.cells and len(e.original) == len(e.working)
    ref = e.visit(library(lambda _: None)).reference
    restored = e.restore(ref)
    for item, g in zip(restored.origin, restored.visual.cells, strict=True):
        assert im.crop(item["box"]).convert("RGBA").tobytes() == g.rgba
