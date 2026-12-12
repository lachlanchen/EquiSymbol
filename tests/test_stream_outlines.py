"""Test the exact and unknown branches, including genuinely ambiguous shapes."""

from dataclasses import replace
import orjson
import pytest

from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio, Glyph
from radial.stream_raster import Tiles
from radial.stream_tape import Joint
from radial.stream_visible import Visible, INDEX, PIN
from radial.stream_outlines import PREFIX, Impressions


@pytest.fixture(scope="module")
def viewer():
    if not INDEX.is_file() or any(
        not (PREFIX / r["path"]).is_file() for r in orjson.loads(INDEX.read_bytes())["faces"]
    ):
        pytest.skip("requires the matching font package")
    sp = Spellings(Tiles.load())
    return Visible.load(Joint(Alphabet.native(sp, StreamCodec.load(INDEX.parents[1] / "bytes.json"))))


def test_unique_and_unlisted(viewer):
    t = "𒀭 𓁹\n𡚾\ue123"
    s = viewer.inspect(t)
    assert s.reading.project() == t
    assert [i for i, v in s.projection.hits] == [0, 2, 4]
    assert len(s.lexical.bank) == 0
    assert len(s.tape.bank) == 3
    assert viewer.inspect(s.archive()).reading.project() == t
    assert viewer.inspect(s.framed()).reading.project() == t
    assert viewer.inspect(s.framed()).archive() == s.archive()


def test_preserve_alias_without_guess(viewer):
    t = "AΑА水⽔"
    unique = viewer.inspect(t, all_letters=True)
    assert unique.reading.project() == t
    assert not unique.projection.ambiguous
    pure = viewer.inspect(t, pure=True, all_letters=True)
    assert pure.reading.project() == "\ufffc" * 5
    assert len(pure.projection.ambiguous) == 5
    assert len(pure.lexical.bank) == 2
    assert pure.tape.words == pure.lexical.words
    assert len(set(x[1] for x in pure.projection.hits)) == 2
    assert viewer.inspect(pure.framed()).reading.project() == pure.reading.project()


def test_alias_with_text_metadata(viewer):
    raw = viewer.eyes.isolated("口")
    altered = replace(raw, text="A", suggested="B", confidence=1)
    assert viewer.inspect(Folio((altered,))).reading.project() == "\ufffc"
    assert (
        viewer.eyes.project(viewer.joint, Folio((altered,))).reading.project(suggestions=True)
        == "\ufffc"
    )


def test_non_image_index_rejected(viewer):
    with pytest.raises(ValueError):
        Impressions.load(INDEX, PIN[:-1] + "0")
    assert viewer.eyes.isolated(chr(0x10FFFF)) is None


def test_pixel_edit_and_restore(viewer):
    raw = viewer.eyes.isolated("𒀭")
    edited = Glyph(64, 64, raw.rgba[:-1] + b"\x00", text="文")
    s = viewer.inspect(Folio((edited, edited, raw)))
    assert len(s.lexical.bank) == 1
    assert s.reading.project() == "\ufffc\ufffc𒀭"
    assert viewer.inspect(s.framed()).visual.cells[0].rgba == edited.rgba
    assert viewer.inspect(s.archive()).visual.cells[-1].rgba == raw.rgba


def test_digest_is_not_a_class(viewer, monkeypatch):
    from radial import stream_outlines

    eyes = viewer.eyes
    accurate = eyes.isolated("𒈗")
    changed = replace(accurate, rgba=accurate.rgba[::-1])
    key = stream_outlines.fingerprint(accurate.rgba)
    monkeypatch.setattr(stream_outlines, "fingerprint", lambda _: key)
    assert eyes.matches(accurate) == ("𒈗",)
    assert not eyes.matches(changed)


def test_desk_roundtrip_from_files(viewer):
    from types import SimpleNamespace
    from radial.stream_desk import Desk, b64, mark, read_outline, decode

    app = Desk(
        SimpleNamespace(joint=viewer.joint, model=SimpleNamespace()), {}, books=False, outlines=viewer
    )
    seq = "𓁹𒀭𡚾A水"
    s = viewer.inspect(seq)
    events = []
    app.handle(dict(op="outlines", input=dict(eqg=b64(s.archive())), view="isolated"), events.append)
    wire = events[-1]["data"]
    assert wire["outlines"]["unambiguous"] == 3
    assert wire["outlines"]["cells"] == 5
    combined = viewer.inspect(decode(wire["eqg"]))
    for source in [combined.framed(), mark(app.agent, {"eqg": wire["eqg"]}), combined.visual]:
        text, f = read_outline(viewer, source)
        assert text.project() == seq[:3] + "\ufffc" * 2
        assert f.visual.fingerprint == wire["fingerprint"]
    app.handle(dict(op="outlines", input=dict(eqg=wire["eqg"]), view="reading"), events.append)
    assert events[-1]["data"]["objects"] == ((3, 0), (4, 1))


def test_desk_paper_scan_is_not_a_frame(viewer):
    from radial.stream_folio import png
    from radial.stream_desk import read_outline

    file = png(viewer.eyes.isolated("𓁹").original())
    projection, ink = read_outline(viewer, file)
    assert ink.visual.cells[0].rgba == viewer.eyes.isolated("𓁹").rgba
    assert projection.project() == "𓁹"
    assert read_outline(viewer, "Oxford") == ("Oxford", None)


def test_unframed_row(viewer):
    from radial.stream_unframed import detect
    from radial.stream_folio import png
    from PIL import Image

    row = Image.new("RGBA", (3 * 64, 64), (25, 40, 75, 93))
    row.paste(viewer.eyes.isolated("𓁹").original(), (0, 0))
    assert detect(viewer.eyes, row) is None
    row.paste(viewer.eyes.isolated("𓁹").original(), (128, 0))
    assert detect(viewer.eyes, row) is None
    row.paste(viewer.eyes.isolated("𒀭").original(), (128, 0))
    detected = detect(viewer.eyes, png(row))
    assert detected.evidence == (0, 2)
    assert viewer.inspect(detected.folio).reading.project() == "𓁹\ufffc𒀭"
    assert detected.folio.cells[1].rgba == bytes((25, 40, 75, 93)) * 4096
    assert detect(viewer.eyes, row.resize((96, 32))) is None
