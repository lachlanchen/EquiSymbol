from collections import Counter
from hashlib import sha256
import numpy as np
import pytest
import torch
from PIL import Image
from radial.ilm import ink
from radial.ilm.paper import Layout
from radial.ilm.point import Point
from research.ilm_book_controls import Geometry
from research.emit_book_point import crop, picture_report
from research.check_book_point import verify_cell, source_lines, query_output


def test_two_readings():
    torch.manual_seed(15)
    g = np.random.default_rng(54)
    page = Image.fromarray(g.integers(256, size=(64, 320, 4), dtype=np.uint8))
    boxes = tuple(tuple((i * 16, h, i * 16 + 16, h + 32) for i in range(20)) for h in (0, 32))
    layout = Layout(
        page, page.size, False, 0.0, tuple((a, a) for a in boxes), sha256(page.tobytes()).hexdigest()
    )
    tape, x, line, bb = ink.features(layout)
    m = {"fixed": Point(False), "predict": Point(False), "learned": Point(True)}
    ids = [dict(id="a", donor="b"), dict(id="b", donor="c"), dict(id="c", donor="a")]
    q = g.integers(256, size=(6, 2, 24, 268), dtype=np.uint8)
    sizes = np.array([3, 4, 2, 3, 3, 7], np.int32)
    out = picture_report(
        ids, x, line, dict(query=q, length=sizes), m, Counter(), Geometry(1.0, 1, 3), 0.4, True
    )
    assert len(out) == 12
    for k in range(2):
        records = [r[2] for r in out[6 * k : 6 * k + 6]]
        for arm in m:
            drift = list(
                query_output(
                    m[arm], q[:, k], sizes, source_lines(x, line), False, [v[arm] for v in records]
                )
            )
            assert max(drift) < 1.0e-5
    for face, i, arms in out:
        assert len(arms) == 7
        for details in arms.values():
            for idx in details["index"]:
                emitted = crop(tape, bb, line, idx)
                assert verify_cell(idx, emitted, tape.cells, bb, line) == (idx != -2)
    v = crop(tape, bb, line, 75)
    assert verify_cell(75, v, tape.cells, bb, line)
    with pytest.raises(ValueError):
        verify_cell(75, dict(v, visual="0" * 64), tape.cells, bb, line)
    with pytest.raises(ValueError):
        crop(tape, bb, line, 32 * 19 + 1)
