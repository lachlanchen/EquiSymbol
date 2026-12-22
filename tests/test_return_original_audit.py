"""Pixel and search-bound checks on synthetic examples."""

import copy
import numpy as np
from PIL import Image
import pytest
from research.return_original import emit, seal
from equisymbol.visual_dialogue import return_original as m


def test_suffix():
    rng = np.random.default_rng(284)
    first = np.linspace(-20.0, 3.0, 93)
    dots = rng.uniform(-1.0, 1.0, size=93)
    fast = m.locate(first, dots.__getitem__)
    full = m.locate(first, dots.__getitem__, complete=True)
    assert fast.visited == 32
    order = np.argsort(-first, kind="stable")
    record = dict(
        **fast.compact(),
        values=fast.values.tolist(),
        ns=18,
        dense=dict(
            **full.compact(),
            values=full.values.tolist(),
            identical=True,
            max_error=0.0,
            ns=25,
        ),
    )
    seal.certified(first, order, record, True)
    for key, value in (
        ("visited", 33),
        ("choice", 0),
        ("remaining_upper", -273.0),
        ("change", 120.0),
        ("score", 1e30),
        ("padded", 31),
    ):
        with pytest.raises(AssertionError):
            seal.certified(first, order, record | {key: value}, True)
    mutated = copy.deepcopy(record)
    mutated["dense"]["values"][-1] = 37.0
    with pytest.raises(AssertionError):
        seal.certified(first, order, mutated, True)


def test_pixels(monkeypatch):
    rng = np.random.default_rng(312)
    size = [256, 647]
    img = Image.fromarray(rng.integers(0, 256, size=(*size[::-1], 3), dtype=np.uint8))
    rows = [
        dict(ordinal=k, rgb=str(k), id=k, size=size, donor=1 - k, language="en")
        for k in (0, 1)
    ]
    y = rows[0] | dict(
        answer="a",
        foreign="f",
        arrays="t",
        sites=3,
        cue={"answer": dict(present=True), "foreign_y": dict(present=False)},
    )
    data = dict(
        blank=np.array([5.0, 1.0, 2.0], np.float32),
        answer=np.zeros(3, np.float32),
        question=np.zeros(3, np.float32),
        ids=np.array([7, 32, 24]),
        location=np.zeros(3),
        foreign_y=np.zeros(3, np.float32),
        foreign_q=np.zeros(3, np.float32),
        boxes=np.asarray([[0, 0, *size], [2, 1, 3, 27], [2, 5, 23, 54]]),
    )
    y["arms"] = {
        "combined": dict(
            choice=0, **emit.previous.emit.Original(img).take(data["boxes"][0])
        )
    }
    q = m.g.word(m.g.gray(img), data["boxes"][0])
    monkeypatch.setattr(
        emit, "tile", lambda a, b, foreign=False: None if foreign else q
    )
    m.torch.set_num_threads(1)
    net = m.matcher().eval()
    rec = emit.one(rows, 0, y, img, data, [1, 2], (net, net), True)
    seal.verify(rec, y, img, data)
    rec["arms"]["reduced"]["glyph"] = "invalid"
    with pytest.raises(AssertionError):
        seal.verify(rec, y, img, data)
