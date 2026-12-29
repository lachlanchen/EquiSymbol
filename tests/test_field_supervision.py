import numpy as np
import torch
from PIL import Image, ImageDraw
import pytest

from research.printed_fields import teach as t
from equisymbol.document_eye import field_sight as m


def fixture():
    pic = Image.new("RGB", (320, 128), "white")
    ImageDraw.Draw(pic).rectangle((120, 39, 161, 49), fill="black")
    rows = [
        dict(box=[0.25, 0.25, 0.50, 0.50], tag=[0.60, 0.25, 0.70, 0.50]),
        dict(box=[0.25, 0.70, 0.75, 0.90], tag=None),
    ]
    return t.Sheet.make(pic, rows)


def test_paired_offsets_are_invertible():
    fig = fixture()
    y = t.targets(fig.marks, 128, 320)
    z = torch.zeros((13, 32, 80))
    z[[0, 10, 1]] = torch.from_numpy(y[[0, 2, 4]] * 14 - 7)
    z[2:10] = torch.from_numpy(y[5:13])
    z[11:13] = torch.from_numpy(y[13:])
    a, b = m.interpret(z, (320, 128), 4)
    assert a.head == (80, 32, 160, 64)
    assert a.tag == (192, 32, 224, 64) and b.tag is None
    assert b.head == (80, 90, 240, 115)
    good = t.loss(z[None], torch.from_numpy(y[None]))
    assert good < 0.01
    z[5] += 2
    assert t.loss(z[None], torch.from_numpy(y[None])) > good


def test_sampling_keeps_annotations_with_raster():
    x = fixture()
    g = np.random.default_rng(99)
    for i in range(20):
        image, coords = x.ink(i % 2, g)
        assert image.shape == (192, 384)
        assert coords[0].sum() + coords[2].sum() >= 1
        assert x.read(i % 2, rng=g).shape == (32, m.STRIP)
        assert x.read(0, True, rng=g).shape == (32, m.STAMP)
    with pytest.raises(ValueError):
        x.read(1, True)
    z = torch.randn((1, 13, 48, 96), requires_grad=True)
    loss = t.loss(z, torch.from_numpy(coords[None]))
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_word_loss_matches_repeated_label_alignment():
    x = torch.full((1, 4, 27), -17.0)
    x[0, torch.arange(4), [1, 12, 0, 12]] = 11.0
    word = t.shapes(["all"])
    assert t.read_loss(x, word) < 1e-4
    assert t.read_loss(x, t.shapes(["al"])) > 1.0
    for text in ("1", "AB", "a" * 17, "a-", "dì"):
        with pytest.raises(ValueError):
            t.labels(text)
