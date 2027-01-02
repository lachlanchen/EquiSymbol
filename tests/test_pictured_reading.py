"""Checks on addressed cells, unsupported mappings and requests."""

from types import SimpleNamespace
import json
import pytest
from PIL import Image
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Glyph, Folio
from equisymbol.column_reading.scan import Scan
from equisymbol.pictured_reading import desk, server, cli


def illustration():
    im = Image.new("RGBA", (90, 35), "white")
    im.putpixel((9, 12), (0, 0, 0, 255))
    im.putpixel((65, 11), (90, 0, 0, 255))
    boxes = [[4, 6, 21, 18], None, [62, 6, 81, 18]]
    cells = Folio(tuple(Glyph.from_image(im.crop(b or [0, 0, 5, 12])) for b in boxes))
    a = SimpleNamespace(eqr=PairedStrip(cells, cells).eqr)
    areas = [
        dict(role="left", box=[0, 0, 45, 35]),
        dict(role="right", box=[45, 0, 90, 35]),
    ]
    parts = [dict(begin=0, end=1, role="left"), dict(begin=2, end=3, role="right")]
    return im, Scan(a, boxes, dict(regions=areas, parts=parts, ordered=True)), parts


def test_pixel_and_geometry():
    im, v, p = illustration()
    m = desk.describe(im, v, p)
    assert m["size"] == [90, 35] and m["cuts"][1] is None
    v.layout["regions"][0]["box"][2] = 20
    with pytest.raises(ValueError, match="region"):
        desk.describe(im, v, p)
    v.layout["regions"][0]["box"][2] = 45
    im.putpixel((9, 12), (255, 255, 255, 255))
    with pytest.raises(ValueError, match="strokes"):
        desk.describe(im, v, p)


def test_separator_and_span_checks():
    im, v, p = illustration()
    p[1]["begin"] = 1
    with pytest.raises(ValueError, match="range"):
        desk.describe(im, v, p)
    v.cuts.pop()
    with pytest.raises(ValueError, match="locations"):
        desk.describe(im, v, p)


def test_without_photograph(monkeypatch):
    for arg in ["text", b"eqread01", [1, 2, 3]]:
        assert desk.picture(arg) is None
    img, v, p = illustration()
    monkeypatch.setattr(desk.scan, "scan", lambda *args, **kw: v)
    assert desk.locate(None, img, "columns")[0] == v.reading
    v.cuts[0] = [5, 6, 22, 18]
    assert desk.locate(None, img, "columns") == (None, None)


def test_switches_and_layout():
    raw = server.script().decode()
    assert raw.count("function drawStrip(result)") == 1
    assert '"X-Layout"' in raw and '"X-Alphabet"' in raw
    assert "markIndex(current);" in raw
    for name in ["en", "zh"]:
        assert "Object.assign(" + name + "," in raw
    with pytest.raises(SystemExit):
        cli.choices(["--text", "abc", "--alphabet", "standard"])
    _, _, _, opts = cli.choices(
        ["--text", "abc", "--question", "abc?", "--layout", "columns"]
    )
    assert vars(opts) == json.loads('{"layout":"columns","alphabet":null}')


def test_cli_paths(tmp_path):
    im, _, _ = illustration()
    p = tmp_path / "image.png"
    im.save(p)
    assert desk.picture(p).tobytes() == im.tobytes()
    assert desk.picture(tmp_path / "view.EQR") is None
    with pytest.raises(ValueError, match="megapixels"):
        desk.picture(Image.new("L", (1, 10)))
