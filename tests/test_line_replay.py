"""Independent RGB filter construction and page contrast checks."""

from io import BytesIO
import struct
import zlib
from types import SimpleNamespace
from PIL import Image, PngImagePlugin
import numpy as np
import torch
import pytest

from equisymbol import line_replay as replay, line_capture as original


def chunk(kind, b):
    return (
        struct.pack(">I", len(b)) + kind + b + struct.pack(">I", zlib.crc32(kind + b))
    )


def encode(x, offset=0):
    h, w, _ = x.shape
    prev = np.zeros_like(x[0], dtype=int)
    out = bytearray()
    for i, line in enumerate(x.astype(int)):
        kind = (i + offset) % 5
        left = np.vstack((np.zeros(3, dtype=int), line[:-1]))
        across = np.vstack((np.zeros(3, dtype=int), prev[:-1]))
        p = left + prev - across
        values = np.stack((left, prev, across))
        closest = np.take_along_axis(
            values, np.argmin(abs(values - p), axis=0)[None], axis=0
        )[0]
        pred = (0, left, prev, (left + prev) // 2, closest)[kind]
        out.append(kind)
        out.extend((line - pred).astype("u1").tobytes())
        prev = line
    data = zlib.compress(bytes(out))
    header = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    return (
        replay.PNG
        + header
        + chunk(b"IDAT", data[:5])
        + chunk(b"IDAT", data[5:])
        + chunk(b"IEND", b"")
    )


def test_exact_projection():
    assert replay.decoder()[0] is not None
    rng = np.random.default_rng(8)
    for w in (2, 7, 8, 9, 17, 70, 225):
        for shift in range(5):
            page = rng.integers(0, 256, (35, w, 3), dtype="u1")
            page[3:9] = 120
            page[15:22] = page[14]
            raw = encode(page, shift)
            pic = replay.png(raw)
            assert pic.tobytes() == page.tobytes() == Image.open(BytesIO(raw)).tobytes()
            ink, cuts = replay.project(pic)
            assert np.array_equal(ink, original.prepare(pic))
            assert cuts == original.intervals(pic)


def test_polarities_and_optional_loader():
    for value in (0, 110, 127, 128, 152, 255):
        pic = Image.new("RGB", (311, 132), (value,) * 3)
        pic.paste(255 - value, (0, 12, 311, 22))
        pic.paste(255 - value, (3, 48, 300, 86))
        ink, cuts = replay.project(pic)
        assert np.array_equal(ink, original.prepare(pic))
        assert cuts == original.intervals(pic)
        f = BytesIO()
        info = PngImagePlugin.PngInfo()
        info.add_text("kind", "unknown")
        pic.save(f, format="PNG", pnginfo=info)
        assert replay.png(f.getvalue()) is None
    f = BytesIO()
    pic.convert("RGBA").save(f, format="PNG")
    assert replay.png(f.getvalue()) is None
    raw = encode(np.full((20, 20, 3), 128, dtype="u1"))
    assert replay.png(raw + b"extra") is None and replay.png(raw[:-1]) is None


def test_ordered_packet():
    from PIL import ImageDraw

    pic = Image.new("RGB", (512, 180), "white")
    ImageDraw.Draw(pic).multiline_text(
        (19, 16),
        "Clouds above the water\nShore in the distance",
        fill="black",
        spacing=33,
    )
    seq = np.array([0, 3, 3, 0, 4, 0, 96, 0], dtype=np.uint8)
    camera = SimpleNamespace(_paths=lambda jobs: [seq] * len(jobs))
    a = replay.packet(camera, pic)
    b = next(original.Camera.read(camera, [pic]))
    assert len(b.lines) >= 2
    assert np.array_equal(a.cuts, b.reading.cuts)
    assert a.visual.cells == b.reading.visual.cells


def test_cpu_runs_frozen_graph_body_in_order():
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(8, 5))
    with pytest.raises(ValueError, match="frozen"):
        replay._Eye(net)
    replay_body = replay._Eye(net.eval().requires_grad_(False))
    for i in (0, 1, 4):
        x = torch.full((1, 2, 4), float(i))
        assert torch.equal(replay_body(x), net(x))
    assert replay_body.plain == 3 and replay_body.circuits == {}
