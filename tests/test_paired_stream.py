from hashlib import sha256
import pytest
from PIL import Image

from equisymbol.paired_stream import PairedStrip, parts, pack
from equisymbol.compose import compose
from radial.stream_folio import Folio, Glyph
from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier


def example():
    image = Image.new("RGBA", (13, 11), "white")
    image.putpixel((2, 6), (21, 44, 120, 255))
    mark = Glyph.from_image(image)
    return PairedStrip(
        Folio((mark, mark)), Folio((mark, compose("木").page.ink.cells[0]))
    )


def test_mark_without_spelling_and_intervention():
    pair = example()
    a, b = parts(pair.eqr)
    assert Carrier.receive(lexicon(), a).characters == (None, None)
    assert Carrier.receive(lexicon(), b).characters == (None, "木")
    x = PairedStrip.loads(pack(a, b))
    assert x == pair
    y = PairedStrip.loads(pack(a, a))
    assert y.select(0, 1) == pair.select(0, 1)
    assert y.select(1, 2).reading != pair.select(1, 2).reading
    assert y.original == pair.original
    with pytest.raises(ValueError):
        x.select(-1, 1)


def test_crop_contact_sheet():
    pair = example()
    image = pair.observation()
    assert PairedStrip.from_observation(image) == pair
    for j, box in enumerate(image.boxes):
        assert Glyph.from_image(image.original.crop(box)) == pair.original.cells[j]


def test_boundaries():
    pair = example()
    raw = pair.eqr
    a, b = parts(raw)
    with pytest.raises(ValueError):
        PairedStrip.loads(raw, limit=1)
    with pytest.raises(ValueError):
        PairedStrip.loads(raw, limit=4097)
    with pytest.raises(ValueError):
        PairedStrip.loads(pack(a, compose("a").page.eqg))
    with pytest.raises(ValueError):
        pack(b"", b)
    with pytest.raises(ValueError):
        PairedStrip(pair.original, Folio(()))
    for q in [raw[:-1], raw + b"x", b"0" * 100, b"", b"X" + raw[1:], raw[:-2] + b"!!"]:
        with pytest.raises(ValueError):
            parts(q)
    damaged = raw[:8] + b"\x00" * 4 + raw[12:-32]
    with pytest.raises(ValueError):
        parts(damaged + sha256(damaged).digest())


def test_inner_integrity():
    x, y = parts(example().eqr)
    for altered in [b"q" + y[1:], y[:-2], y[:32] + bytes([y[32] ^ 3]) + y[33:]]:
        with pytest.raises(ValueError):
            PairedStrip.loads(pack(x, altered))
