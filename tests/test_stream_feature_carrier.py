from dataclasses import replace
from hashlib import sha256
import struct
import zlib
import numpy as np
from PIL import Image, ImageDraw
import torch
import pytest
from radial import stream_feature_carrier as c
from radial.stream_brush import Brush


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(281)
    net = Brush(c.COUNT, 128).eval().requires_grad_(False)
    reader = c.DeferredReader(net, [chr(i + 0x20000) for i in range(c.COUNT)], 0.55)
    return c.FeatureCamera(reader, "42" * 32)


def marked():
    x = Image.new("RGBA", (86, 122), "white")
    d = ImageDraw.Draw(x)
    d.rectangle((4, 5, 56, 11), fill="black")
    d.line((38, 18, 61, 94), fill="black", width=12)
    x.putpixel((0, 0), (255, 71, 21, 0))
    return x


def test_aligned_model_and_edit(model):
    x = marked()
    raw = model.forward(x)
    y = c.Plane.from_field(raw)
    v = model.inspect(raw)
    assert y.glyph.rgba == x.tobytes() == v.reading.glyph.rgba
    assert not y.delta and y.changed is None
    assert c._to_wire(raw) == y.to_bytes()
    assert np.array_equal(raw, c.Plane.from_bytes(y.to_bytes()).field)
    expected = model.layer.capture(model.reader.read(x, field=True))
    assert np.array_equal(expected, v.field)
    new = model.layer.letters[9]
    changed = model.intervene(raw, new)
    assert model.inspect(changed).reading.decision == "edited"
    assert model.inspect(changed).reading.text == new
    assert np.array_equal(model.layer.intervene(expected, new), model.inspect(changed).field)
    assert np.array_equal(model.intervene(changed), raw)
    with pytest.raises(ValueError):
        model.intervene(raw, "X")


def test_blank_and_mixed_batch(model):
    pictures = [Image.new("L", (12, 12), 255), marked(), marked().resize((39, 54))]
    ref = model.reader.batch(pictures, field=True)
    p = model.planes(pictures)
    assert p[0].blank and not p[1].blank
    assert np.array_equal(p[0].field, model.forward(pictures[0]))
    with pytest.raises(ValueError):
        model.intervene(p[0].field, model.layer.letters[2])
    for v, q in zip(ref, p, strict=True):
        assert np.array_equal(model.layer.capture(v), model.inspect(q.field).field)


def test_large_noise(model):
    rng = np.random.default_rng(725)
    data = rng.integers(256, size=(640, 896, 4), dtype="u1")
    im = Image.fromarray(data)
    v = model.forward(im)
    assert len(v) == c.width(data.size + c._FIXED)
    old = c.Plane.from_field(v)
    assert old.glyph.rgba == im.tobytes()
    assert len(old.to_bytes()) == data.size + c._FIXED


def test_checksum_and_semantic_guards(model):
    p = model.planes([marked()])[0]
    packet = p.to_bytes()
    for bad in [
        packet[4:],
        packet + b"\0",
        packet[:-1],
        packet[:-32] + bytes(32),
        replace(p, features=struct.pack("<f", float("nan")) + p.features[4:]).to_bytes(),
        replace(p, delta=zlib.compress(bytes(c.COUNT))).to_bytes(),
        replace(p, delta=zlib.compress(bytes([2]) * c.COUNT)).to_bytes(),
        replace(p, delta=zlib.compress(bytes([1]) * (c.COUNT + 1))).to_bytes(),
        replace(p, check=bytes(32)).to_bytes(),
        replace(p, model=bytes(32)).to_bytes(),
    ]:
        with pytest.raises(ValueError):
            model.from_bytes(bad)
    malformed = bytearray(packet[:-32])
    struct.pack_into("<II", malformed, 8, 2**31, 2**16)
    with pytest.raises(ValueError):
        c.Plane.from_bytes(bytes(malformed) + sha256(malformed).digest())
    field = p.field
    field[0] ^= 1
    with pytest.raises(ValueError):
        c.Plane.from_field(field)
    with pytest.raises(ValueError):
        c.Plane.from_field(np.ones(4096, dtype="i8") << 60)


def test_last_unit_plane():
    a = np.zeros(c.COUNT, dtype=np.int64)
    b = a.copy()
    b[0], b[2] = 1, -1
    assert c._diff(a, a) == b""
    assert np.array_equal(a + c._restore_delta(c._diff(b, a)), b)
    b[3] = 2
    with pytest.raises(ArithmeticError):
        c._diff(b, a)


def test_overflow_and_dimensions(model):
    for count in [-1, True, 2**70]:
        with pytest.raises(ValueError):
            c.width(count)
    with pytest.raises(ValueError):
        model.forward(Image.new("L", (1024, 1025)))
    with pytest.raises(ValueError):
        model.planes([Image.new("L", (1024, 1024))] * 9)
    with pytest.raises(ValueError):
        model.planes([])
