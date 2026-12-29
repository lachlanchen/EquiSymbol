from types import SimpleNamespace
from PIL import Image
import numpy as np
import pytest
import torch
from equisymbol import camera_intervals as precise, reading_pace as pace
from equisymbol.ink_span import camera


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_lift(channels):
    rng = np.random.default_rng(512244)
    for size in (1, 2, 5, 30, 161, 793):
        for trial in range(10):
            a = np.full((61, size, channels), 255, np.uint8)
            if trial:
                a[:, :, :] = rng.integers(0, 256, a.shape, dtype=np.uint8)
                a[::2, ::3] = 255
                if trial % 3 == 1:
                    a[:, : size // 2] = 255
                if trial % 4 == 0:
                    a[:] = 253
            img = Image.fromarray(a[:, :, 0] if channels == 1 else a)
            sites = []
            for u, v in ((0, 7), (9, 45), (46, 61)):
                count = rng.integers(1, min(41, size + 4))
                # Coincident integer centres and partial projections at an edge
                x = sorted(rng.integers(0, size, count).tolist())
                sites.extend(
                    (p, u, min(size, p + int(rng.integers(1, 22))), v) for p in x
                )
            actual = pace.recut(img, sites)
            assert list(map(tuple, actual)) == list(
                map(tuple, precise.source_cuts(img, sites))
            )


def test_right_and_blank_filter():
    class Sensor:
        def __call__(self, x):
            n, _, width = x.shape
            grid = torch.zeros(n, width // 4, 37)
            grid[..., 0] = 1
            grid[..., 4] = 2
            grid[1, 1, 0] = -1
            return grid, torch.arange(n * width // 4).reshape(n, width // 4, 1)

    desk = SimpleNamespace(
        adaptive=SimpleNamespace(optical=SimpleNamespace(eye=Sensor()))
    )
    instance = SimpleNamespace(
        device="cpu", desk=desk, locations=torch.empty((2, 8192, 3), dtype=torch.long)
    )
    field = pace.Field(np.zeros((3, 32, 24), np.uint8), [0, 16, 4], [], [], True)
    coords, points = pace.Camera.sites(instance, field, 0)
    assert coords.tolist() == [[1, 3, 1], [1, 11, 1], [1, 15, 1], [2, 3, 1]]
    assert points.squeeze(-1).tolist() == [6, 8, 9, 12]


def test_variable_rows():
    rng = np.random.default_rng(2)
    for widths in ((40,), (20, 80, 60), (320, 64, 144, 12)):
        raw = np.zeros((len(widths), 32, max(widths)), np.uint8)
        sites = []
        truth = []
        for i, w in enumerate(widths):
            plane = rng.integers(0, 255, (32, w), np.uint8)
            plane[:, ::6] = 0
            raw[i, :, :w] = plane
            px = np.arange(2, w, 4)
            sizes = rng.integers(1, 33, len(px))
            cuts = camera.split_line(plane, px, sizes)
            truth.extend([[a, i * 32, b, (i + 1) * 32] for a, b in cuts])
            sites.extend((i, a, b) for a, b in zip(px, sizes))
        source = pace.Field(raw, list(widths), [], [], False)
        assert source.boxes(None, sites) == truth


def test_grid_and_unruled_fallback():
    s = SimpleNamespace(
        picture=Image.new("RGB", (1024, 32 * 34), "black"), adaptive=False
    )
    with pytest.raises(pace.Ordinary):
        pace.Field.make(s)
    s = SimpleNamespace(picture=Image.new("RGB", (175, 108), "white"), adaptive=True)
    with pytest.raises(pace.Ordinary):
        pace.Field.make(s)
    assert pace.recut(s.picture, []) == []
