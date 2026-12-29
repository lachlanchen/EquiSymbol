import numpy as np
import pytest
import torch

from equisymbol import page_reflow as p


def sample():
    boxes = np.array(
        [
            [2, 1, 6, 10],
            [7, 1, 12, 10],
            [2, 11, 6, 20],
            [7, 11, 12, 20],
            [2, 22, 6, 31],
            [7, 22, 12, 31],
        ],
        np.int32,
    )
    ink = np.full((33, 32), 245, dtype=np.uint8)
    gaps = np.array([True, False, False, False, False, False])
    marks = torch.arange(6)[:, None]
    for i, (x, y, r, b) in enumerate(boxes):
        ink[y:b, x:r] = 255 if gaps[i] else i
    return ink, (boxes, gaps, marks)


def test_insert_with_original_ink():
    paper, raw = sample()
    (a, b, d), ix = p.insert(paper, raw)
    assert ix == (2, 5)
    assert b.tolist() == [True, False, True, False, False, True, False, False]
    kept = np.delete(a, ix, axis=0)
    assert np.array_equal(kept, raw[0])
    assert d.flatten().tolist() == [0, 1, 1, 2, 3, 3, 4, 5]
    for k in ix:
        x, y, r, s = a[k]
        assert paper[y:s, x:r].min() == 245 and r - x == 3


def test_no_synthesis_or_join_before_an_existing_gap():
    paper, raw = sample()
    paper[1:10, 12:18] = 80
    assert p.insert(paper, raw)[1] == (4,)
    raw[1][4] = True
    assert p.insert(paper, raw)[1] == ()
    raw[1][:] = False
    assert p.insert(paper, raw)[1] == ()
    _, raw = sample()
    assert p.insert(paper[:, :13], raw)[1] == ()
    with pytest.raises(ValueError):
        p.insert(paper, (*raw[:2], raw[2][:-1]))


def test_visible_traces_and_budget(monkeypatch):
    paper, raw = sample()
    paper[:, 12:15] = 244
    monkeypatch.setattr(p.limits, "PAGE", 7)
    (b, gap, z), slots = p.insert(paper, raw)
    assert (
        slots == (2,) and b[2].tolist() == [15, 1, 18, 10] and len(gap) == len(z) == 7
    )
    assert p.insert(paper, (b, gap, z))[1] == ()
