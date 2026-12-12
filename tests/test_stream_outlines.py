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
