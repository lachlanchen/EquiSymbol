import numpy as np
import torch
import pytest
from equisymbol.ink_span import camera
from equisymbol.late_cuts import boxes, coordinates, draw
from equisymbol.ink_span.answer import Answer
from PIL import Image


def slow(raw, sites):
    out = []
    for i in range(len(raw)):
        same = sites[sites[:, 0] == i]
        for left, r in camera.split_line(raw[i], same[:, 1], same[:, 2]):
            out.append([left, i * 32, r, i * 32 + 32])
    return out


def test_blank_first_or_last_and_empty_gaps():
    raw = np.zeros((7, 32, 12), np.uint8)
    raw[1:4, 3:24, 4:7] = 173
    sites = np.array(
        [
            [1, 0, 3],
            [1, 4, 1],
            [1, 11, 1],
            [2, 0, 5],
            [2, 1, 9],
            [2, 11, 32],
            [3, 6, 11],
        ]
    )
    assert boxes(raw, sites) == slow(raw, sites)
    with pytest.raises(ValueError):
        boxes(raw, np.array([[5, 0, 11]]))
    with pytest.raises(ValueError):
        boxes(raw, sites[::-1])


def test_simultaneous_traversal():
    rng = np.random.default_rng(10232)
    for size in (8, 32, 103, 257, 1024, 2048):
        for density in (0.1, 0.93, 1.0):
            for _ in range(8):
                raw = rng.integers(
                    256, size=(rng.integers(1, 9), 32, size), dtype=np.uint8
                )
                raw *= rng.random(raw.shape) < density
                items = []
                for i in range(len(raw)):
                    if not raw[i].any():
                        continue
                    marks = rng.choice(
                        size, size=rng.integers(1, size // 3 + 1), replace=False
                    )
                    for c in sorted(marks):
                        items.append([i, c, rng.integers(1, 33)])
                sites = np.array(items, dtype=int)
                assert boxes(raw, sites) == slow(raw, sites)


def test_known_grid_index():
    data = torch.full((2, 8, 37), -1.0)
    data[1, 3, [0, 4, 36]] = 3
    data[0, 4, [0, 1, 6]] = 2
    ix = torch.where(data[..., 0] >= 0)
    assert coordinates(data, ix).tolist() == [[0, 16, 2], [1, 15, 32]]


def test_missing_sites():
    image = Image.new("L", (8, 32), 255)
    empty = draw(image, [], [], (0,) * 6, None)
    assert empty.record() == Answer("no_passage", [], [], (0,) * 6).record()
    assert draw(image, [[1, 0, 4, 32]], [], None, None).status == "no_question"
    assert (
        draw(image, [[1, 0, 4, 32]], [[]] * 129, None, None).status == "question_limit"
    )
