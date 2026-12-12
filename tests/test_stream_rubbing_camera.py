import numpy as np
from PIL import Image
import pytest
import torch
from radial.stream_rubbing_camera import RubbingCamera, Spot, decode, plane, admits, merge
from radial.stream_folio import Folio
from research.stream_rubbings import rectangle, square, overlaps


class Peaks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        shape = (len(x), 1, x.shape[-2] // 4, x.shape[-1] // 4)
        heat = torch.full(shape, -100.0)
        heat[:, 0, 48, [25, 50, 75]] = 50.0
        heat[:, 0, 1, 50] = 50.0
        return heat, torch.full((len(x), 4, *shape[2:]), 10.0), heat


def test_full_picture():
    x = np.random.default_rng(11).integers(0, 256, (256, 512, 4), dtype=np.uint8)
    q = Image.fromarray(x)
    sensor = RubbingCamera(Peaks().eval(), [512], 0.3)
    inspect = sensor.inspect(q)
    assert inspect.accepted
    assert [p.box for p in inspect.spots] == [(i, 56, i + 20, 76) for i in (92, 192, 292)]
    assert [a.rgba for a in inspect.glyphs.cells] == [q.crop(s.box).tobytes() for s in inspect.spots]
    assert Folio.join(inspect.glyphs.pages()).fingerprint == inspect.glyphs.fingerprint
    assert all(a.text is None for a in inspect.glyphs.cells)
    assert sensor.locate([q, q]) == [inspect.spots, inspect.spots]


def test_non_square():
    shape = Image.new("L", (1024, 256), 55)
    z, g = plane(shape, 512)
    assert z[191].min() == 255 and z[192].max() == 55
    assert decode((13, 1, 0.8, 7, 8, 5, 9), g) is None
    assert decode((13, 48, 0.8, 7, 8, 5, 9), g).box == (94, 0, 118, 22)
    with pytest.raises(ValueError):
        plane(shape, 828)
    with pytest.raises(ValueError):
        RubbingCamera(Peaks(), [512], 0.2)


def test_admission():
    a, b, c = (Spot((i, 3, i + 10, 12), score) for i, score in zip([5, 33, 68], [0.22, 0.07, 0.24]))
    assert not admits((a, c))
    assert not admits((b, b, c))
    assert admits((a, b, c))
    p = Spot((5, 3, 14, 12), 0.8)
    assert merge((a, b, c), (p,)) == (p, c, b)
    assert merge((), ()) == ()


def test_notation():
    image = Image.new("L", (48, 120), 255)
    image.paste(20, (1, 2, 7, 57))
    crop = rectangle(image, "0.8,1,12,60")
    assert crop == (0, 1, 12, 61)
    tile = square(image.crop(crop))
    assert tile.shape == (64, 64) and tile.min() == 20 and (tile[:, :25] == 255).all()
    with pytest.raises(ValueError):
        rectangle(image, "30,0,44,44")


def test_leak():
    def pair(n, w):
        return (dict(piece=n, pixels="a", size=[w, 6]), {})

    assert overlaps(dict(train=[pair(0, 4), pair(1, 5)], dev=[pair(2, 4)])) == {"train": [0], "dev": [2]}


def test_coordinates():
    from research.train_stream_rubbing_camera import remap, SIDE

    centres = torch.tensor(
        [[[265.0, 229.0, 12.0, 32.0, 0.0], [420.0, 72.0, 17.0, 15.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]]
    )
    x = remap(
        centres, torch.tensor([[256.0, 256.0]]), torch.tensor([[1.25, 1.5]]), torch.tensor([[-1.0, 1.0]])
    )
    assert x[0, 0].tolist() == [SIDE / 2 - 11.25, SIDE / 2 - 40.5, 15.0, 48.0, 0.0]
    assert not x[0, 1:].any()


def test_selection():
    from research.stream_rubbing_baselines import options, counts, table

    variants = [
        dict(f1=f, levels=s, cut=c)
        for (f, s, c) in [
            (0.6, [512], 0.2),
            (0.604, [768], 0.45),
            (0.602, [512], 0.1),
            (0.602, [512], 0.3),
        ]
    ]
    assert options(variants) == variants[-1]
    truth = [(0, 0, 10, 10), (4, 0, 14, 10)]
    pred = [Spot((1, 0, 11, 10), 0.15), Spot((0, 0, 8, 10), 0.5)]
    a, b, c = counts(truth, pred, (0.05, 0.2, 0.6))
    assert a == (2, 2, 2) and b == (2, 1, 1) and c == (2, 0, 0)
    assert table(c)["f1"] == 0
