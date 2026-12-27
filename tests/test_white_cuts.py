"""Physical equality, geometry and the local objective of projection cuts."""

from itertools import combinations, product

import cv2
import numpy as np
from PIL import Image
import pytest

from equisymbol import language, white_cuts as w


def independent(page):
    assert page.mode == "RGB"
    stream = w.split(page)
    assert not stream.fragments and stream.count <= w.layout.LIMIT
    white = Image.new("RGB", page.size, "white")
    occupied = Image.new("L", page.size)
    for p, g in zip(stream.places, stream.marks, strict=True):
        assert occupied.crop(p.box).getbbox() is None
        occupied.paste(1, p.box)
        assert max(g.width, g.height) <= 2000
        tile = g.original().convert("RGB")
        assert page.crop(p.box).tobytes() == tile.tobytes()
        white.paste(tile, p.box)
    assert page.tobytes() == white.tobytes()
    restored = language.see(stream)
    assert restored.image.tobytes() == page.tobytes()
    return restored


def test_brute_force_cuts():
    for n in range(1, 10):
        for row in product((0, 1), repeat=n):
            ink = [i for i, value in enumerate(row) if value]
            possible = {
                (a + b + 1) // 2: b - a - 1 for a, b in zip(ink, ink[1:]) if b > a + 1
            }
            for h, cap in product((1, 4, 12), range(1, 6)):
                intervals = w.intervals(np.array(row), h, cap)
                assert intervals[0][0] == 0 and intervals[-1][1] == n
                assert all(a < b for a, b in intervals) and len(intervals) <= cap
                assert all(b == c for (_, b), (c, _) in zip(intervals, intervals[1:]))
                gain = {k: 4 * v * h - 16 for k, v in possible.items()}
                optimal = max(
                    sum(gain[k] for k in subset)
                    for count in range(cap)
                    for subset in combinations(gain, count)
                )
                assert sum(gain[b] for _, b in intervals[:-1]) == optimal


def test_stable_gap_ties_and_impossible_capacity():
    a = np.array([1, 0, 1, 0, 1, 0, 1])
    assert w.intervals(a, 50, 2) == ((0, 1), (1, 7))
    assert w.intervals(a, 50, 3, gap=2) == ((0, 7),)
    assert w.intervals(a, 4, 4) == ((0, 7),)
    with pytest.raises(ValueError):
        w.intervals(np.ones(2001), 9, 1)


def test_faint_colours_and_white(tmp_path):
    page = Image.new("RGB", (500, 131), "white")
    assert len(independent(page).glyphs) == 0
    for y, ink in enumerate(((255, 255, 254), (255, 254, 255), (254, 255, 255))):
        page.putpixel((y * 71 + 11, y * 50 + 1), ink)
    page.paste("black", (401, 40, 440, 60))
    packet = independent(page)
    raw = language.png(page)
    assert w.photograph(raw) == packet
    path = tmp_path / "sample.png"
    path.write_bytes(raw)
    w.main([str(path), "--out", str(tmp_path / "first")])
    assert language.Source.open(tmp_path / "first") == packet


def test_native_alpha_and_random():
    rgba = Image.new("RGBA", (31, 40), (1, 50, 40, 0))
    rgba.putpixel((2, 17), (0, 0, 1, 1))
    photo = w.photograph(rgba)
    assert photo.image.getpixel((2, 17)) == (254, 254, 254)
    assert photo.image.getpixel((0, 0)) == (255, 255, 255)
    with pytest.raises(ValueError):
        w.split(rgba)
    for w1, h1 in [(1, 1), (186, 3), (413, 356), (37, 2029)]:
        a = np.random.default_rng(w1 + h1).integers(0, 256, (h1, w1, 3), dtype=np.uint8)
        independent(Image.fromarray(a))


def test_caps_and_spans():
    cv2.setNumThreads(1)
    a = np.full((10, 12345, 3), 255, dtype=np.uint8)
    a[:, ::2] = 0
    assert len(independent(Image.fromarray(a)).glyphs) == 4096
    b = np.full((1500, 241, 3), 255, dtype=np.uint8)
    b[::6, ::3] = 0
    assert len(independent(Image.fromarray(b)).glyphs) <= 4096
    assert len(independent(Image.new("RGB", (2001, 2001), "black")).glyphs) == 4


def test_repetition_and_pixel_edits():
    text = w.ink.snapshot("馬 馬 馬")
    page = independent(text)
    assert len(page.glyphs) >= 3
    assert (
        w.tape.Stream.unpack(page.files).render("remainder").getextrema()
        == ((255, 255),) * 3
    )
    assert page.image.tobytes() == text.tobytes()
    with pytest.raises((TypeError, ValueError)):
        w.photograph("馬")
    with pytest.raises(ValueError):
        w.photograph(b"")
