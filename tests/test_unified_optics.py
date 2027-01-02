"""Pressure-camera boundaries and recovery of the source colour plane."""

from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
from radial.stream_folio import Folio, Glyph
from equisymbol.stream_camera import Observation
from equisymbol.letter_parts.port import Port, stamp
from equisymbol.paired_stream import parts
from equisymbol.unified_ink.optics import Camera, verified
from research.unified_ink.capture import confirm


def scene():
    src = Image.new("RGBA", (40, 21), "orange")
    src.paste((10, 11, 20, 255), box=(17, 4, 31, 9))
    raw = ((6, 2, 17, 20), (17, 4, 31, 14))
    signs = Folio(tuple(Glyph.from_image(src.crop(r)) for r in raw))
    return src, Observation(src, signs, Folio(signs.cells[::-1]), raw, ())


def test_raw():
    pic, v = scene()
    seq = verified(pic, v)
    b = seq.stream.eqr
    spec = (stamp(parts(b)[1]), stamp(np.asarray(v.boxes, "<i4").tobytes()))
    confirm(b, v.boxes, spec)
    with pytest.raises(ValueError):
        confirm(b, v.boxes[::-1], spec)
    with pytest.raises(ValueError):
        confirm(b, v.boxes, ("0" * 64, spec[1]))
    with pytest.raises(ValueError):
        verified(Image.new("RGBA", pic.size, "red"), v)
    with pytest.raises(ValueError):
        verified(pic, replace(v, source=v.visual))


def test_view(monkeypatch):
    pic, v = scene()
    monkeypatch.setattr("equisymbol.stream_camera.observe", lambda sensor, img: v)
    eye = Port(Camera(None), "stroke", "example")
    field = eye.field(pic)
    assert field.site["source"] == stamp(field.packet)
    assert field.kind == "image" and field.site["cuts"] == v.boxes
    assert field.packet == eye.field(field.packet).packet
    assert eye.field(field.packet).site is None
    assert eye.field(parts(field.packet)[0]).kind == "single"
