"""Adversarial and algebraic controls. No model or script labels required."""

from __future__ import annotations
from hashlib import sha256
from dataclasses import replace
import pytest
import numpy as np
import torch
from PIL import Image
from radial.stream_folio import Glyph, Folio
from radial.stream_brush_carrier import (
    Carrier,
    Camera,
    COUNT,
    Q,
    SIZE,
    DATA,
    MAX_ROWS,
    MAX_WIRE,
    _check_scores,
    _transform,
    _bounded_zlib,
    OFFSET,
    LIMIT,
)
from radial.stream_field import walsh


@pytest.fixture(scope="module")
def layer():
    return Carrier([chr(0x20000 + i) for i in range(COUNT)], 0.60, "30" * 32)


def glyph(w=33, h=44):
    x = np.random.default_rng(1938).integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    x[:5, :, 3] = 0
    return Glyph.from_image(Image.fromarray(x), text="示", suggested="字")


def fixture(layer):
    scores = np.full(COUNT, -32.0)
    scores[-4] = 32.0
    return layer.compose(glyph(), scores, probability=0.01)


def test_joint_transports_no_identity(layer):
    g = glyph()
    x = fixture(layer)
    assert x.dtype == np.int64 and x.shape == (1, SIZE)
    view = layer.inspect(x)
    z = view.reading
    assert z.decision == "reading" and z.text == layer.letters[-4]
    assert z.glyph.original().tobytes() == g.rgba and z.glyph.text is z.glyph.suggested is None
    assert np.array_equal(view.field, x)
    recovered = layer.from_bytes(view.to_bytes())
    assert np.array_equal(x, recovered.field) and recovered.reading.glyph.rgba == g.rgba
    with pytest.raises(ValueError):
        Carrier(layer.letters[::-1], layer.threshold, "30" * 32).from_bytes(view.to_bytes())
    with pytest.raises(ValueError):
        Carrier(layer.letters, layer.threshold, "31" * 32).inspect(x)


def test_exact_field_edits_and_source_independence(layer):
    s = fixture(layer)
    v = layer.inspect(s)
    changed = layer.intervene(s, layer.letters[23])
    result = layer.inspect(changed)
    assert result.changed == 23 and result.reading.decision == "edited"
    assert result.reading.text == layer.letters[23]
    assert v.raster == result.raster and v.reading.glyph.rgba == result.reading.glyph.rgba
    expected = np.zeros(COUNT, dtype=np.int64)
    expected[23] = OFFSET
    assert np.array_equal(result.coefficients - v.coefficients, expected)
    assert np.array_equal(layer.intervene(changed), s)
    assert np.array_equal(
        layer.intervene(changed, layer.letters[5]), layer.intervene(s, layer.letters[5])
    )
    assert layer.from_bytes(result.to_bytes()).changed == 23
    # Another physical shape can share the same readout.
    t = layer.compose(glyph(4, 9), v.logits, probability=0.01)
    assert layer.inspect(t).reading.guesses == v.reading.guesses and not np.array_equal(s, t)
    assert layer.inspect(t).reading.glyph.rgba != v.reading.glyph.rgba
    with pytest.raises(ValueError):
        layer.intervene(s, "A")


def test_unlisted_noisy_picture_and_blanks(layer):
    g = glyph(417, 554)
    t = layer.compose(g, None)
    assert len(t) > 1
    view = layer.from_bytes(layer.inspect(t).to_bytes())
    assert np.array_equal(view.field, t) and view.reading.glyph.rgba == g.rgba
    assert view.reading.text is None and view.reading.decision == "blank"
    with pytest.raises(ValueError):
        layer.intervene(t, layer.letters[42])
    z = layer.compose(g, np.zeros(COUNT), probability=0.01)
    target = layer.letters[COUNT - 1]
    y = layer.intervene(z, target)
    assert layer.inspect(y).reading.text == target and (z[1:] == y[1:]).all()
    assert layer.inspect(z).reading.decision == "uncertain"
    assert layer.inspect(z).reading.guesses == layer.letters[:5]
    with pytest.raises(ValueError):
        layer.compose(glyph(1025, 1024), None)


def test_bounds_parity_and_wire_integrity(layer):
    s = fixture(layer)
    wire = layer.inspect(s).to_bytes()
    for raw in [
        wire[:-3],
        wire + b"x",
        bytes(MAX_WIRE + 1),
        b"0" * 256,
        bytes([wire[0] ^ 1]) + wire[1:],
    ]:
        with pytest.raises(ValueError):
            layer.from_bytes(raw)
    for bad in [s.astype("f8"), s[:, :-1], np.tile(s, (MAX_ROWS + 1, 1)), s.reshape(-1)]:
        with pytest.raises(ValueError):
            layer.inspect(bad)
    for value in [1 + int(s[0, 3]), -(2**63), 2**63 - 1]:
        bad = s.copy()
        bad[0, 3] = value
        with pytest.raises(ValueError):
            layer.inspect(bad)
    for pos in [-35, 4 + COUNT * 8, 4 + COUNT * 8 + 36]:
        bad = bytearray(wire[:-32])
        bad[pos] ^= 1
        with pytest.raises(ValueError):
            layer.from_bytes(bytes(bad) + sha256(bad).digest())
    with pytest.raises(ValueError):
        _check_scores(np.full(COUNT, LIMIT + 1, dtype=np.int64), False)


def test_lossless_padded_extreme_and_direct_walsh(layer):
    for value in [LIMIT + OFFSET, -LIMIT]:
        v = np.full((1, SIZE), value, dtype=np.int64)
        v[0, -DATA:] = -(2**31)
        assert np.array_equal(v, _transform(_transform(v, False), True))
    a = np.zeros((1, SIZE), np.int64)
    a[0, 28] = Q
    assert np.array_equal(_transform(a, False)[0], layer._direction(28) * Q)
    d = walsh(torch.from_numpy(a).double()).numpy() * 256
    assert np.array_equal(d, _transform(a, False))
    import zlib

    blob = zlib.compress(bytes(3000))
    for b, n in [(blob + b"Z", 3000), (blob, 4000), (blob, 10), (blob[:-1], 3000)]:
        with pytest.raises(ValueError):
            _bounded_zlib(b, n)
    t = layer.compose(
        Glyph.from_image(Image.new("RGBA", (57, 89))), np.zeros(COUNT), group=True, probability=0.7
    )
    assert layer.inspect(t).reading.decision == "group"


def test_stream_layer(layer):
    from radial.stream_brush import Hypothesis

    class R:
        letters = layer.letters
        threshold = layer.threshold

        def read(self, image, field):
            assert field
            a = torch.zeros(1, SIZE, dtype=torch.float64)
            a[0, -DATA - 2] = 22
            return Hypothesis(
                Glyph.from_image(image), None, (), (), 0, 0.0, False, "reading", walsh(a)[0]
            )

    c = Camera(R(), "30" * 32)
    g = glyph()
    stream = Folio((g, replace(g, text="山")))
    one, two = c.fields(stream)
    assert np.array_equal(one, two)
    assert layer.inspect(one).reading.text == layer.letters[-2]
    assert layer.inspect(two).reading.glyph.rgba == g.rgba
