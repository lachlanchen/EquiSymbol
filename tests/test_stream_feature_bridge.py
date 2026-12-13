from types import SimpleNamespace
from dataclasses import dataclass
from PIL import Image
import pytest
from radial import stream_feature_bridge as b
from radial.stream_folio import Folio, Glyph
from radial.stream_feature_carrier import FeatureCamera
from radial.stream_brush import Brush
from radial.stream_brush_field import DeferredReader


@dataclass(frozen=True)
class Captured:
    folio: Folio

    def verify(self):
        assert self.folio.cells


@dataclass(frozen=True)
class Request:
    seen: Captured
    question: Captured | None = None


def test_roundtrip_interception(monkeypatch):
    net = Brush(24956, 128).eval().requires_grad_(False)
    bridge = b.Bridge(
        FeatureCamera(DeferredReader(net, [chr(i + 0x20000) for i in range(24956)], 0.9), "ba" * 32)
    )
    im = Image.new("RGBA", (18, 16), "white")
    im.putpixel((6, 6), (0, 0, 0, 255))

    def cell(i):
        im.putpixel((7, 7), (i, 0, 0, 0))
        return Glyph.from_image(im, text="A", box=(0, 0, 18, 16))

    first, second = cell(4), cell(5)
    marker = first.anonymous()
    fo = Folio((first, marker, second))
    q = Request(Captured(fo), Captured(Folio((second,))))
    out, u, v = bridge.request(q)
    assert u.positions == (0, 0, 1) and u.restored == fo and out == q
    assert v.positions == (0,) and v.at(0) is not None
    assert u.at(1) != u.at(2) and u.at(0) == u.at(1)
    assert u.restored.cells[0].rgba is not first.rgba
    assert bridge.raw(u.at(1)).cells[0].anonymous() == marker
    assert bridge.inspect(u.at(2))[1].reading.glyph.rgba == second.rgba
    assert u.receipt()["features"] == 2
    monkeypatch.setattr(b, "EXPOSE", 1)
    x = bridge.convey(fo)
    assert x.positions == (0, 0, -1) and x.at(2) is None
    assert x.restored == fo and x.receipt()["processed"] == 2
    with pytest.raises(ValueError):
        bridge.convey(SimpleNamespace())
