"""Protect the unaided pixel path and both sides of the portable readout gate."""

import base64
from copy import deepcopy
from PIL import Image
import pytest
from equisymbol import revise
from radial import build_line_pen as builder
from research.glyph_law.student.browser.reader import verify, sheets


def test_extension():
    package = builder.web.pack_blobs(dict(wasm=b"untouched"))
    card = dict(writer=4107678, eye=908352)
    original = builder.web.html_bytes(package, card)
    reader = builder.web.pack_blobs(dict(wasm=b"scanner"))
    app = builder.install(original, reader)
    for name, count in [(b"data", package), (b"lines", reader), (b"card", card)]:
        assert revise._span(app, name)[2] == count
    assert b"connect-src 'none'" in app and b"LineReader" in app
    for name, raw in sheets.pictures():
        path = builder.web.HOME / ("line_" + name + ".png")
        assert (
            base64.b64decode(revise._span(app, b"sheets")[2][name], validate=True)
            == raw
            == path.read_bytes()
        )
    with pytest.raises(ValueError):
        builder.install(app, reader)
    with pytest.raises(ValueError):
        builder.install(original.replace(b"pen.cut(img", b"pen.split(img"), reader)


def test_gate():
    rows = [
        dict(
            typed=8,
            local_valid=True,
            browser_valid=True,
            edits=1,
            local_edits=1,
            input_exact=i < 60,
            reply_exact=i >= 4,
        )
        for i in range(64)
    ]
    panel = dict(
        scan=dict(network=0, draft=True, typed_source=True, restored=dict(restored=True)),
        original=dict(requests=0, edited=True),
    )
    signals = dict(en=panel, zh=panel)
    summary = verify.summarize(rows)
    assert summary["same_input_and_reply"] == 56 and summary["typed_cells"] == 512
    assert verify.passes(summary, signals, True)
    assert not verify.passes(summary, signals, False)
    for key in ("input_exact", "reply_exact"):
        changed = deepcopy(rows)
        changed[9].pop(key)
        assert not verify.passes(verify.summarize(changed), signals, True)
    assert not verify.passes(summary, {"en": panel}, True)
    panel["scan"]["draft"] = False
    assert not verify.passes(summary, signals, True)


def test_original_pixels():
    image = Image.new("RGBA", (5, 4), (13, 8, 99, 35))
    image.putpixel((1, 1), (48, 24, 16, 21))

    def one(box):
        piece = image.crop(box)
        return [*piece.size, base64.b64encode(piece.tobytes()).decode()]

    a = one((1, 1, 3, 3))
    b = one((2, 1, 4, 3))
    obs = dict(
        cells=[a],
        positions=[0],
        hits=[dict(slot=None, box=[1, 1, 3, 3], line=0, position=0, original=a)],
        bands=[dict(line=0, width=2, pixels=base64.b64encode(bytes(64)).decode(), count=1)],
    )
    out, used = verify.unpack(obs, image)
    assert out == used
    for obj, key, bad in [
        (obs, "positions", [None]),
        (obs["hits"][0], "box", [2, 1, 4, 3]),
        (obs, "cells", [b]),
        (obs["hits"][0], "original", b),
    ]:
        old = obj[key]
        obj[key] = bad
        with pytest.raises(AssertionError):
            verify.unpack(obs, image)
        obj[key] = old
