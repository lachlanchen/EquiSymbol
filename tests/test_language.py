"""The public language boundary. These tests do not substitute for model replies."""

from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from equisymbol import language as ll
from radial.ilm.tokens import Pieces, vocabulary
from radial.stream_folio import png


ASSETS = Path("evidence/stream-v1")


def test_one_wire_image_for_text_tokens_and_glyphs(tmp_path):
    s = "日期是哪一天？ Next Thursday, 2:30 pm."
    text = ll.see(s)
    ids = vocabulary().encode(s)
    assert text == ll.see(Pieces.native(ids))
    assert text == ll.see(Pieces.external([s.encode()[:1], s.encode()[1:]]))
    assert text == ll.see(text.read().glyphs)
    assert text == ll.see(text.files["glyphs.eqg"])
    assert text == ll.see(text.read())
    text.save(tmp_path / "strip")
    assert text == ll.see(tmp_path / "strip")
    assert text.read().spelling() == s
    with pytest.raises(FileExistsError):
        text.save(tmp_path / "strip")
    with pytest.raises(TypeError):
        ll.see(ids)
    with pytest.raises(TypeError):
        text.files["bad"] = b"bad"


def test_physical_authority_and_absent_transcription(tmp_path):
    site = ASSETS / "open-library" / "browser"
    packet = (site / "drawings.eqg").read_bytes()
    assert ll.see(site / "drawings.eqg").read().spelling() is None
    mixed = ll.see(site / "answer.eqg")
    output = ll._reply(
        {"stop": "end", "text": "metadata must never replace the glyphs"},
        {"answer.eqg": packet, "answer.png": png(ll.see(packet).image)},
        {"question": mixed},
    )
    assert output.text == "\ufffc" * len(output.glyphs)
    assert len(output.glyphs) == 2
    assert output.packet.unidentified and output.eqg == packet
    assert ll.see(output) == ll.see(output.eqg)
    output.save(tmp_path / "issued")
    assert ll.see(tmp_path / "issued/answer.eqg") == ll.see(output)
    assert ll.see(tmp_path / "issued/source/question") == mixed
    with pytest.raises(ValueError):
        ll.see(packet[:-1])


def test_image_right_through_detector_and_back(tmp_path):
    im = Image.new("RGB", (289, 112), "white")
    p = ImageDraw.Draw(im)
    p.rectangle((17, 38, 219, 56), fill=(121, 111, 185))
    p.line((8, 8, 257, 81), fill=(156, 16, 13), width=3)
    p.point((288, 111), (253, 255, 255))
    data = png(im)
    camera = ll.glyph_page.public_detector()
    a = ll.see(im, camera=camera)
    assert a == ll.see(data, camera=camera)
    assert "page.bin" in a.files and all(not k.endswith(".png") for k in a.files)
    assert a.image.tobytes() == im.tobytes()
    a.save(tmp_path / "marks")
    b = ll.Source.open(tmp_path / "marks")
    assert b == a and b.image.size == im.size and b.image.tobytes() == im.tobytes()
    assert b.read().spelling() is None
    assert ll.see(b.read()) == a
    with pytest.raises(ValueError):
        ll.Source(dict(b.files, **{"glyphs.eqg": data}))


def test_invalid_reference_never_writes():
    model = ll.Model(None, None)
    with pytest.raises(ValueError):
        model.ask("Hi", page="abc", reference="auto")
    with pytest.raises(ValueError):
        model.ask("Hi", reference=True, arm="gain")
    with pytest.raises(ValueError):
        model.ask("Hi", limit=True)
    with pytest.raises(ValueError):
        model.ask("Hi", reference=1)
    model.close()
    with pytest.raises(RuntimeError, match="Closed"):
        model.see("Hello again")
    missing = ll._reply({"stop": None}, {}, {"question": ll.see("hello")})
    assert missing.eqg is None and missing.text is None
    with pytest.raises(ValueError):
        ll.see(missing)


def test_reject_unverified_metadata():
    clean = ll.see("84")
    with pytest.raises(ValueError):
        ll.Source({**clean.files, "transcript": b"66"})
    with pytest.raises(TypeError):
        ll.Source({"glyphs.eqg": bytearray(clean.files["glyphs.eqg"])})
    with pytest.raises(ValueError):
        ll.see(ll.Folio(()))


def test_return_to_tokens_only_when_exact():
    text = ll.see("一条船")
    changed = text.replace(2, ll.see("鱼").glyphs.cells[0])
    assert text.read().spelling() == "一条船"
    assert changed.read().spelling() == "一条鱼"

    def emit(item):
        return ll._reply(
            {"stop": "close"},
            {"answer.eqg": item.files["glyphs.eqg"], "answer.png": png(item.image)},
            {"question": text},
        )

    r = emit(changed)
    assert r.text == "一条鱼"
    assert ll.see(Pieces.native(r.ids)) == ll.see(r)
    x = ll.see(ASSETS / "open-library" / "browser" / "drawings.eqg")
    result = emit(changed.replace(2, x.glyphs.cells[1]))
    assert result.ids is None and result.text == "一条\ufffc"
    assert result.glyphs.cells[2] == x.glyphs.cells[1]
    assert len(repr(result)) < 64 and len(repr(changed)) < 64
