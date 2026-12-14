from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
import torch

from radial.stream_one_sign import (
    cutoff,
    Single,
    original,
    project,
    AutoInput,
    Sensor,
    GlyphInput,
    Folio,
    Glyph,
)


def create():
    a = np.full((19, 23, 4), 255, dtype=np.uint8)
    a[2:18, 9:12, :3] = 30
    a[0, 0] = [11, 20, 40, 0]
    a[1, 1] = [60, 30, 20, 87]
    png = BytesIO()
    Image.fromarray(a).save(png, "PNG")
    return png.getvalue(), a


def test_single_sign_restores_invisible_colours_and_frame():
    raw, a = create()
    sensor = SimpleNamespace(threshold=0.8, weight_sha="local", probability=lambda img: 0.89)
    reader = AutoInput(sensor)
    view = reader.inspect(raw)
    assert view.index[0]["mode"] == "whole"
    assert len(view.visual) == 1 and view.visual.cells[0].rgba == a.tobytes()
    files = reader.export(view)
    assert Folio.join([files["input-000.png"]]) == view.visual
    assert reader.unpack(files["input.html"]) == view.visual
    assert "camera" not in vars(reader)


def test_tie_calls_camera(monkeypatch):
    raw, _ = create()
    ref = Folio((Glyph.from_image(Image.new("RGB", (2, 1))),))

    def camera(self, value):
        assert value == raw
        return ref, dict(mode="page")

    monkeypatch.setattr(GlyphInput, "part", camera)
    reader = AutoInput(SimpleNamespace(threshold=0.95, weight_sha="x", probability=lambda im: 0.95))
    x = reader.inspect(raw)
    assert x.visual == ref and x.index[0]["mode"] == "page"


def test_cutoff_and_rejections():
    for n in (1, 99, 100, 111, 201, 8192):
        neg = np.linspace(0.798, 1, n)
        t = cutoff(neg)
        assert t >= 0.8 and (neg > t).sum() <= n // 100
    assert cutoff([0.93] * 101) == 0.93
    assert cutoff([0.1] * 205) == 0.80
    for bad in ([], [1.1], [np.nan], [-0.5], [[0.2], [0.3]]):
        with pytest.raises(ValueError):
            cutoff(bad)


def test_projection_and_no_hidden_photometry():
    raw, a = create()
    x = original(raw)
    y = Image.fromarray(a)
    y.putpixel((0, 0), (255, 255, 255, 0))
    v, r = project(x)
    w, s = project(y)
    assert (v == w).all() and s == r and v.shape == (48, 48)
    torch.manual_seed(0)
    net = Single().eval()
    assert sum(p.numel() for p in net.parameters()) < 100000
    sensor = Sensor(net, 0.80, sha256(b"x").hexdigest())
    assert sensor.probability(y) == sensor.probability(x)
    assert sensor.probability(Image.new("RGBA", (120, 121))) == 0
    with pytest.raises(ValueError):
        net(torch.zeros((2, 48, 48)), torch.zeros(1))
