"""Positioned packets are closed and keep all ink, including missed regions."""

from base64 import b64encode
from hashlib import sha256
from types import SimpleNamespace as Box

import pytest
from PIL import Image

from equisymbol.document_eye import placed, conversation, pages
from equisymbol.language import see
from equisymbol.visual_dialogue import layout
from radial.stream_folio import Glyph


def frame():
    image = Image.new("RGB", (90, 72), "white")
    image.paste("navy", (4, 6, 41, 25))
    image.putpixel((89, 71), (77, 33, 19))
    return image


def locate(im):
    return see(
        layout.Page.take(
            im,
            (
                layout.Place((3, 4, 22, 23), 0, 0.85),
                layout.Place((18, 7, 33, 28), 2, 0.97),
            ),
        )
    )


def test_transfer_without_header_substitution():
    src = locate(frame())
    raw = placed.pack(src)
    assert placed.size(src) == len(raw)
    restored = placed.item(dict(kind="eqp", value=b64encode(raw).decode("ascii")))
    assert placed.pack(restored) == raw and restored.files == src.files
    assert placed.image(restored).tobytes() == frame().tobytes()
    for wrong in (
        raw[:-1],
        b"",
        b"fake" + raw[4:],
        raw + b"trailing",
        raw[:-1] + bytes([255 - raw[-1]]),
    ):
        with pytest.raises(ValueError):
            placed.unpack(wrong)
    for bad in (
        raw[:-32] + b"unread",
        raw[:-33] + bytes([255 - raw[-33]]),
        raw[:8] + b"\xff" * 4 + raw[12:-32],
    ):
        with pytest.raises(ValueError):
            placed.unpack(bad + sha256(bad).digest())
    with pytest.raises(ValueError):
        placed.pack(see("abc"))
    with pytest.raises(ValueError):
        placed.item(dict(kind="eqp", value="a!"))


def test_undetected_and_overlapping_ink():
    untouched = frame()
    empty = see(layout.Page.take(untouched, ()))
    assert placed.unpack(placed.pack(empty)).image.tobytes() == untouched.tobytes()
    assert (
        placed.unpack(
            placed.pack(see(layout.Page.take(Image.new("RGB", (80, 32), "white"), ())))
        )
        .read()
        .positions
        == ()
    )
    src = locate(untouched)
    donor = Image.new("RGB", untouched.size, "red")
    altered, indices = placed.overlay(src, donor)
    assert indices == (0, 1)
    assert len(placed.unpack(placed.pack(altered)).glyphs) == 2
    expected = untouched.copy()
    for r in src.read().positions:
        expected.paste(donor.crop(r.box), r.box)
    assert expected.tobytes() == altered.image.tobytes()
    assert src.image.tobytes() == frame().tobytes()
    assert placed.overlay(src, frame())[1] == ()
    with pytest.raises(ValueError):
        placed.overlay(src, donor.resize((80, 33)))
    tile = Glyph.from_image(donor.crop((0, 0, 7, 10)))
    changed = src.replace(1, tile)
    assert (
        placed.unpack(placed.pack(changed)).glyphs == changed.glyphs
        and changed.glyphs != src.glyphs
    )


def test_reuse_received_marks_and_limit(monkeypatch):
    seen = []

    def scan(im):
        seen.append(im)
        return locate(im)

    def ask(q, page, follow):
        assert not follow
        return Box(
            record=dict(
                page=conversation.describe(page.read()),
                question=conversation.describe(q.read()),
                sha256={},
            ),
            files={},
        )

    im = frame()
    out = placed.read(
        Box(ask=ask), Box(see=scan), im, page=placed.unpack(placed.pack(locate(im)))
    )
    assert seen == [im] and out.files["page.eqp"] == out.files["question.eqp"]
    assert out.record["sha256"]["page.eqp"] == pages.sha(out.files["page.eqp"])
    assert out.record["transport"]["page"]["available"]
    monkeypatch.setattr(placed, "LIMIT", 16)
    result = placed.read(Box(ask=ask), Box(see=scan), im, page=im)
    assert not result.files and not result.record["transport"]["page"]["available"]
