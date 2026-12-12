import numpy as np
import pytest
from PIL import Image
from research.emit_stream_rubbing_camera import code, portable
from research.grade_stream_rubbing_camera import assign, spots, prove, pairing_report
from radial.stream_locator import Spot


def test_assignment():
    assert tuple(assign(np.array([[0.65, 0.5], [0.51, 0]]), 0.50)[1]) == (1, 0)
    assert tuple(assign(np.array([[0.21, 0.55], [0.51, 0.5]]), 0.6)[0]) == ()


def test_rebuild():
    im = Image.new("RGB", (50, 65), (42, 0, 2))
    values = (Spot((0, 0, 12, 21), 0.4), Spot((22, 20, 40, 52), 0.5))
    record = portable(im, values)
    assert spots(record) == values
    sample = dict(piece="x")
    row = dict(sample=sample, camera=record, size=[50, 65], admitted=False)
    assert prove(row, sample, im) == 2
    im.putpixel((22, 23), (0, 42, 2))
    with pytest.raises(ValueError):
        prove(row, sample, im)
    assert prove(dict(row, camera=portable(im, ())), sample, im) == 0
    assert code()


def test_boot():
    v = np.array([[2, 2, 1], [2, 2, 1], [1, 1, 1]])
    b = pairing_report(dict(camera=v, clay=v, contrast=np.array([[2, 6, 1], [2, 6, 1], [1, 3, 1]])))
    assert b["clay"]["ci"] == [0.0, 0.0]
    assert b["contrast"]["ci"][0] > 0
