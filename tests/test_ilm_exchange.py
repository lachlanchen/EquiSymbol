from PIL import Image
import pytest

from equisymbol import Folio, Glyph
from equisymbol.exchange import exchange, SHA256


def test_missing_reading():
    cell = Glyph.from_image(Image.new("RGBA", (13, 17), (80, 26, 170, 81)))
    ink = Folio((cell,))
    model = exchange()
    page = model.page(ink)
    rep = page.read(ink)
    assert model.edition == SHA256 and rep.stop == "edge" and rep.origin[0]["position"] == 0
    assert rep.visual == ink and rep.projection.cells == (None,)
    assert Folio.read(rep.png()) == ink
    with pytest.raises(ValueError, match="predictor"):
        page.inspect(ink, [0])


def test_bad_source_pin(tmp_path, monkeypatch):
    import equisymbol.exchange as extension

    p = tmp_path / "other.safetensors"
    p.write_bytes(b"not a model")
    monkeypatch.setattr(extension, "FILE", p)
    with pytest.raises(ValueError, match="checksum"):
        exchange()


def test_empty_input():
    with pytest.raises(ValueError):
        exchange().stream("")
