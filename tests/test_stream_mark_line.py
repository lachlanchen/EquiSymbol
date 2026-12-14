from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from radial import stream_mark_line as checked
from radial.stream_run_camera import Plan


@pytest.mark.parametrize("vertical", [True, False])
def test_read_the_returned_pixels(vertical):
    raw = np.full((41, 149, 4), 255, dtype="u1")
    raw[:, 9:13, :3] = 0
    raw[9:27, 84:90, :3] = 0
    raw[:, 65:75, 3] = 0
    raw[:, 65:75, :3] = 68

    def change():
        return Image.fromarray(raw.transpose(1, 0, 2) if vertical else raw)

    p = Plan(int(vertical), 2, 0.991, (61,))
    reader = SimpleNamespace(plan=lambda _: p, threshold=0.8, digest="abc")
    sensor = SimpleNamespace(probability=lambda x: 0.3, threshold=0.4)
    v = checked.Nested(reader, sensor, 19)
    assert v.threshold == 0.8 and v.digest == "abc"
    assert v.plan(change()) == p and checked.inspect(change(), p, 19) == (2, 2)
    assert not checked.Nested(reader, sensor, 19, "strict").plan(change()).count
    sensor.probability = lambda x: 0.5
    assert checked.Nested(reader, sensor, 19, "strict").plan(change()) == p
    raw[:, 80::2, :3] = 0
    assert not v.plan(change()).count and checked.inspect(change(), p, 19)[1] > 19
    assert checked.Nested(reader, sensor, 19, "corrected").plan(change()) == p
    raw[:, 80:, :3] = 255
    assert checked.inspect(change(), p, 19) == (2, None)
    assert not v.plan(change()).count
    with pytest.raises(ValueError):
        checked.Nested(reader, sensor, 19, "unknown")


def test_frame_limit_and_abstention():
    from radial.stream_folio import SIDE

    assert not checked.valid((0, 0, SIDE - 8, 1))
    assert checked.valid((0, 0, SIDE - 9, 1))
    assert not checked.admissible([], 19)
    p = Plan(-1, 0, 0.39, ())
    assert checked.Nested(SimpleNamespace(plan=lambda image: p), None, 19).plan(None) == p
    assert checked.admissible([19, 1], 19)
    assert not checked.admissible([19, 20], 19)
