"""Optimal grouping and original-pixel invariants, without study pages."""

from itertools import combinations
from random import Random
from types import SimpleNamespace

from PIL import Image
import pytest

from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue import (
    reading,
    reading_windows as w,
    ink_slots,
    print_run,
)


def score(boxes):
    left, top, right, bottom = zip(*boxes, strict=True)
    return max(
        880 * 192, (max(right) - min(left)) * 192, (max(bottom) - min(top)) * 880
    )


def exhaustive(boxes, n):
    for split in combinations(range(1, len(boxes)), n - 1):
        borders = (0, *split, len(boxes))
        yield max(score(boxes[i:j]) for i, j in zip(borders, borders[1:]))


def test_minimax():
    rng = Random(240129)
    for n in range(1, 14):
        for _ in range(5):
            cases = tuple(
                (x, y, x + rng.randrange(1, 2200), y + rng.randrange(1, 800))
                for x, y in (
                    (rng.randrange(5000), rng.randrange(1000)) for _ in range(n)
                )
            )
            for k in range(1, 10):
                count = min(k, n)
                windows = w.partition(cases, k)
                assert len(windows) == count
                assert [i for a in windows for i in range(a.start, a.end)] == list(
                    range(n)
                )
                best = max(a.need for a in windows)
                assert best == min(exhaustive(cases, count))
                assert w.cover(cases, best - 1, k) is None
                assert all(a.need == score(cases[a.start : a.end]) for a in windows)


def test_many_and_ties():
    boxes = [(0, 0, 40, 25)] * 8192
    spans = w.partition(boxes)
    assert len(spans) == 9 and spans == w.partition(boxes)
    assert max(s.need for s in spans) == 880 * 192
    uneven = [(0, 0, 40, 25)] * 4 + [(0, 2000, 40, 2025)]
    assert [v.end for v in w.partition(uneven, 2)] == [4, 5]
    for bad in [
        [],
        boxes * 2,
        [(0, -1, 5, 6)],
        [(True, 0, 3, 4)],
        [(0, 0, 1, 0)],
        [(0, 0, 16385, 6)],
    ]:
        with pytest.raises(ValueError):
            w.partition(bad)
    for bad in [0, False, 10]:
        with pytest.raises(ValueError):
            w.partition(uneven, bad)


def test_passthrough_and_merge():
    mark = Glyph.from_image(Image.new("RGBA", (1151, 200), (20, 40, 113, 0)))
    other = Glyph.from_image(Image.new("RGBA", (1151, 200), (20, 40, 113, 255)))
    cells = Folio((mark, other, mark))
    r = w.from_input(reading.Input(cells), None)
    assert r.method == "glyphs" and r.count == 3
    assert tuple(a.ink for a in r.rows) == (mark, other)
    assert [a["first"] for a in r.rows[0].addresses] == [0, 2]
    page, _ = print_run.proof(cells)
    assert r.scene.getpixel((16, 16)) == (255, 255, 255)
    for row in r.rows:
        for a in row.addresses:
            assert w.original(page, a["box"]) == row.ink
    visible, areas = r.render()
    assert len(areas) == 2 and visible.mode == "RGB"
    assert 0 < areas[0][2] - areas[0][0] <= 880 < mark.width
    assert areas == r.render(labels=False)[1]


def test_routing(monkeypatch):
    image = Image.new("RGB", (300, 201), "white")
    image.putpixel((100, 199), (1, 2, 3))
    src = SimpleNamespace(page=True, picture=lambda: image, positions=())
    monkeypatch.setattr(ink_slots, "locate", lambda *_: ())
    full = w.from_input(src, None)
    assert full.method == "whole" and full.rows[0].ink == Glyph.from_image(image)
    src.positions = (SimpleNamespace(box=(19, 16, 210, 200)),)
    assert w.from_input(src, None).method == "layout"
    monkeypatch.setattr(
        ink_slots, "locate", lambda *_: [SimpleNamespace(box=(100, 199, 101, 200))]
    )
    r = w.from_input(src, None)
    assert r.method == "drawings" and r.rows[0].ink.rgba == bytes((1, 2, 3, 255))
    with pytest.raises(ValueError):
        w.original(image, (0, 0, 301, 200))
