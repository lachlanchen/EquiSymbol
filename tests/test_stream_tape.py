from dataclasses import replace
from pathlib import Path

from PIL import Image
import numpy as np
import pytest
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec, USER
from radial.stream_folio import Folio, Glyph
from radial.stream_raster import Tiles
from radial.stream_tape import Joint


@pytest.fixture(scope="module")
def joint():
    codec = StreamCodec.load(Path(__file__).resolve().parents[1] / "models/glyph-stream/bytes.json")
    return Joint(Alphabet.native(Spellings(Tiles.load()), codec))


def test_mixed_projection_and_no_tag_trust(joint):
    spelling = joint.alphabet.spelling
    hand = Glyph.from_image(Image.new("RGBA", (15, 19), (69, 80, 35, 251)), text="天")
    a = spelling.render("天\ufffc地e\u0301𒀭".encode()).cells
    b = spelling.render(b" is a picture").cells
    f = Folio((*a, hand, *b, hand))
    r, t = joint.transfer(Folio.read(f.framed()))
    assert r.objects == ((len(a), 0), (len(f) - 1, 0)) and t["distinct"] == 1
    assert r.cells.project() == "天\ufffc地e\u0301𒀭\ufffc is a picture\ufffc"
    assert r.addresses == (
        *joint.alphabet.encode("天\ufffc地e\u0301𒀭"),
        joint.start,
        *joint.alphabet.encode(" is a picture"),
        joint.start,
    )
    assert joint.encode(f).words == joint.encode(r.cells).words
    assert joint.transfer(Folio(()))[0].addresses == ()


def test_slight_changes_and_roles(joint):
    letter = joint.alphabet.spelling.cell("a")
    a = letter.pixels().copy()
    a[0, 0, 3] = 254
    b = letter.pixels().copy()
    b[0, 0, 1] = 254
    role = joint.alphabet.action(USER).cells[0]
    f = Folio((letter, Glyph.from_image(Image.fromarray(a)), Glyph.from_image(Image.fromarray(b)), role))
    r, t = joint.transfer(f)
    assert t["distinct"] == 3 and USER not in r.addresses
    assert r.cells.project() == "a\ufffc\ufffc\ufffc"
    src = joint.encode(f)
    with pytest.raises(ValueError, match="reserved"):
        joint.read(replace(src, words=joint.code.pack((USER,))))
    with pytest.raises(ValueError, match="local glyphs"):
        joint.read(replace(src, bank=src.bank.take((2, 1, 0))))
    with pytest.raises(ValueError, match="vocabulary"):
        joint.read(replace(src, vocab=""))
    with pytest.raises(ValueError, match="Unused"):
        joint.read(replace(src, words=joint.code.pack(r.addresses[:-1])))


def test_error_radius(joint):
    src = joint.encode(Folio((Glyph(1, 1, b"\x01\x03\x07\x00"),)))

    def flipped(n):
        changes = np.unpackbits(np.frombuffer(src.words, "u1"))
        changes[:n] ^= 1
        return replace(src, words=np.packbits(changes).tobytes())

    assert joint.read(flipped(joint.code.side // 4 - 1)).errors == ((joint.code.side // 4 - 1, 0),)
    with pytest.raises(ValueError):
        joint.read(flipped(joint.code.side // 4))


def test_repeated_physical_ink(joint):
    rng = np.random.default_rng(20261212)
    objects = tuple(
        Glyph.from_image(Image.fromarray(rng.integers(0, 256, (i + 2, i + 1, 4), dtype=np.uint8)))
        for i in range(10)
    )
    for i in range(18):
        f = Folio(
            tuple(
                objects[k] if k < 10 else joint.alphabet.spelling.cell(chr(k * 97))
                for k in rng.integers(0, 120, 128)
            )
        )
        r, t = joint.transfer(f)
        assert t["corrections"] == 0 and f.fingerprint == r.cells.fingerprint
