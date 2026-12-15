from base64 import b64decode
from hashlib import sha256
import json

from PIL import Image
import pytest

from radial.ilm.paper import BookInput, ROOT, assets
from radial.ilm.language import Model
from radial.ilm.recut import make
from radial.ilm.views import Pair
from radial.stream_folio import Glyph, Folio


def example():
    raw = (ROOT / "docs/book.html").read_bytes()
    return b64decode(json.loads(raw.split(b'id="parameters">', 1)[1].split(b"</script>", 1)[0])["leaf"])


def test_original_monument_and_return():
    raw = example()
    layer = BookInput()
    layout = layer.scan(raw)
    assert layout.vertical and len(layout.bands) == 11
    phase = layout.stream()
    rate = layout.stream("rate")
    assert (len(phase), len(rate)) == (87, 90)
    assert phase == layer.stream(raw)
    assert (phase.cells + rate.cells) == layer.stream(raw, rate).cells
    assert all(g.text is None and g.box is None for g in phase.cells)
    a, b, links = next(layout.paired())
    assert (len(a), len(b), len(links)) == (76, 79, 60)
    assert sum(len(p) for p, _, _ in layout.paired(18)) == 76
    reader = Model(layer=layer)
    ans = reader.read(phase.visual.take([0, 1]), raw)
    assert ans.copy.apply(phase).visual == ans.visual and ans.projection.text is None
    for g, origin in zip(ans.visual.cells, ans.origin, strict=True):
        assert layout.image.crop(origin["box"]).tobytes() == g.rgba
    layout.image.putpixel((0, 0), (1, 1, 1, 0))
    with pytest.raises(ValueError, match="changed"):
        layout.stream()


def test_recut(tmp_path):
    f = tmp_path / "source.jpg"
    f.write_bytes(example())
    d = tmp_path / "reader"
    r = make([f], d, 32)
    assert r["summary"]["groups"] == 60
    doc = json.loads((d / "geometry.json").read_bytes())
    for k, v in doc["files"].items():
        assert sha256((d / k).read_bytes()).hexdigest() == v
    records = [
        Pair.read(json.loads(row), root=d) for row in (d / "pages.jsonl").read_bytes().splitlines()
    ]
    assert sum(len(a.first.source) for a in records) == 76
    assert all(a.first.blank and a.other.blank and len(a.other.source) <= 32 for a in records)
    with pytest.raises(FileExistsError):
        make([f], d)
    with pytest.raises(ValueError, match="Duplicate page"):
        make([f, f], tmp_path / "dup")
    assert not (tmp_path / "dup").exists()


def test_frame_without_detection_and_bad_assets(tmp_path):
    f = Folio((Glyph.from_image(Image.new("RGBA", (21, 45), (0, 4, 4, 65))),))
    layer = BookInput()
    assert layer.stream(f.framed()).cells == f.cells
    with pytest.raises(ValueError, match="explicit cell"):
        layer.scan(f.framed())
    g = tmp_path / "garbled.html"
    g.write_bytes(
        b'<script type="application/json" id="parameters">{"state":"AA==","kernel":"AA=="}</script>'
    )
    with pytest.raises(ValueError, match="verified"):
        assets(g)
