"""Compare pixel-packed training batches to the public visual stream."""

import numpy as np
import torch

from research.glyph_law.agreement import objective as o, sampler as s, material as m
from radial import stream_visible_reply as pen, stream_written_page as pages
from radial.stream_folio import Folio


def test_teacher_paths():
    rng = np.random.default_rng(31)
    q = np.zeros((6, 80), dtype=np.uint8)
    y = np.zeros((6, s.LIMIT), dtype=np.uint8)
    for i, size in enumerate((4, 13, 41, 15, 7, 20)):
        q[i, :size] = rng.integers(1, 8, size, dtype=np.uint8)
        y[i, : i + 1] = rng.integers(1, 11, i + 1, dtype=np.uint8)
    views = torch.ones((8, pen.EYE))
    views *= torch.arange(8)[:, None]
    targets = torch.arange(11) * 2
    ink = (torch.arange(11)[:, None] * torch.ones((1, 256))) / 255
    block = o.block(q, y, views, targets, ink)
    assert block.marks == 21 and block.count == 27
    assert len(block.roles[0]) == 48
    assert block.truth.tolist() == [2 * int(v) for v in y.flatten() if v]
    for i in range(6):
        test = Folio(tuple(pages.square(bytes([v]) * 256) for v in q[i] if v))
        keys = pages.Page.query(test).roles
        n = len(test)
        assert block.roles[i].tolist() == list(keys) + [pen.SOURCE_PAD] * (48 - len(keys))
        assert not block.pixels[i, :2].any() and not block.pixels[i, 2 + n :].any()
        assert block.events[i].tolist() == [pen.DRAW] * (i + 1) + [pen.HALT] + [pen.IGNORE] * (5 - i)
        assert block.history.event[i, 0] == pen.BEGIN and block.history.width[i, 0] == 0
        ink = block.history.ink[i]
        assert not ink[0].any()
        for j, v in enumerate(y[i]):
            assert torch.equal(ink[j + 1], torch.full((3, 256), int(v) / 255))
            assert int(block.history.width[i, j + 1]) == int(v != 0)


def test_visual_codes_and_roles():
    press = m.Press(m.Sources())
    for a, b in [("X + Y = ?", "请计算。"), ("38÷2", "123 * 4987")]:
        for t in a, b:
            assert press.decode(press(t)) == press.source.paper(t).cells
    assert o.rates(s.STEPS)["edge"] == 0.001 * (0.54 - 0.46)
    pairs, lanes = s.schedule()
    assert (len(lanes), len(set(lanes)), s.STEPS) == (9216, 9216, 9216)
    assert np.array_equal(np.sort(pairs.ravel()), np.arange(589824))


def test_widest_request():
    q = np.ones((3, 80), dtype=np.uint8)
    y = np.zeros((3, s.LIMIT), dtype=np.uint8)
    y[:, 0] = 3
    b = o.block(q, y, torch.zeros(2, pen.EYE), torch.arange(11), torch.zeros(11, 256))
    assert tuple(b.pixels.shape) == (3, 84, pen.EYE)
    assert b.events.tolist() == [[pen.DRAW, pen.HALT]] * 3
    assert b.history.ink.shape == (3, 2, 3, 256)
