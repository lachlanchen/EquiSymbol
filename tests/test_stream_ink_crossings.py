"""Physical pictures test the resolution check without any spelling."""

from itertools import product
import numpy as np
from PIL import Image
import pytest

from radial.glyph_input import GlyphInput
from radial.stream_folio import png, Glyph
from radial.stream_ink_crossings import Capture, crossings, decide, ink_extent, count_image, ranked, tail


class FakeEye:
    threshold = 0.8
    weight_sha = "a" * 64

    def __init__(self, value):
        self.value = value

    def probability(self, im):
        return self.value


def scalar(x):
    def runs(rows):
        c = sorted([sum(a != b for a, b in zip(r, r[1:])) for r in rows], reverse=True)
        d = (len(c) + 7) // 8
        return (sum(c[:d]) + d - 1) // d

    return max(runs(x), runs(list(zip(*x))))


def test_exhaustive():
    for values in product([0, 255], repeat=9):
        x = np.array(values, dtype=np.uint8).reshape(3, 3)
        assert ink_extent(x) == scalar(x.tolist()) == crossings(x)
        assert crossings(x) == crossings(x[:, ::-1]) == crossings(255 - x.T)


def test_orientations_and_counts():
    rng = np.random.default_rng(43)
    for h, w in [(17, 9), (11, 19), (33, 55), (1, 10), (28, 1), (1, 1)]:
        mask = rng.integers(0, 2, (h, w), dtype=np.uint8)
        assert ink_extent(mask) == scalar(mask.tolist())
        assert ink_extent(mask) == ink_extent(1 - mask.T[::-1, ::-1])
    assert tail([9] + [4] * 8) == 7
    assert tail([0]) == 0
    with pytest.raises(ValueError):
        tail(np.array([], dtype=int))


def test_ranked():
    for n in (1, 2, 198, 199, 200, 201, 400, 1500, 14700):
        assert ranked(np.arange(n)) == min(n, (199 * (n + 1) + 199) // 200) - 1
    for bad in ([], [1.2, 2.0], [-1, 2], [[1], [2]]):
        with pytest.raises(ValueError):
            ranked(bad)


def test_rgb_alpha_tie_and_threshold():
    x = np.array([[[7, 10, 47, 0], [0, 0, 0, 255], [26, 71, 5, 0]]], dtype=np.uint8)
    p = Image.fromarray(x)
    assert count_image(p) == 2
    assert decide(FakeEye(0.81), 2, p).kept
    assert not decide(FakeEye(0.81), 1, p).kept
    assert decide(FakeEye(0.8), 2, p).crossings is None
    f = Capture(FakeEye(0.9), 2)
    page, info = f.part(png(p))
    assert page.cells == (Glyph.from_image(p),)
    assert not info["whole_veto"] and info["whole_probability"] == 0.9


def test_veto_routes_to_camera(monkeypatch):
    calls = []

    def stub(self, b):
        calls.append(b)
        return b, dict(mode="page")

    monkeypatch.setattr(GlyphInput, "part", stub)
    x = Image.fromarray((np.arange(64, dtype=np.uint8).reshape(8, 8) % 2) * 255).convert("RGBA")
    raw = png(x)
    f = Capture(FakeEye(0.9999), 4)
    page, info = f.part(raw)
    assert calls == [raw] and page == raw and info["whole_veto"]
    assert info["whole_crossings"] == 7 and info["mode"] == "page"
    assert info["whole_probability"] == 0.9999
