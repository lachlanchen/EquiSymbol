from itertools import product
import numpy as np
import pytest
from PIL import Image
from radial import stream_mark_pitch as pitch
from radial.stream_run_camera import Plan


def test_geometry():
    for w, h in product(range(1, 140), repeat=2):
        assert pitch.near(w, h) == (abs(np.log(w / h)) <= np.log(2) / 2)
    for v in (0, 1):
        sz = (200, 100)[:: (-1 if v else 1)]
        p = Plan(v, 2, 0.56, (94,))
        assert pitch.regular(sz, v, p.boxes(sz))
        assert not pitch.regular(sz, 1 - v, p.boxes(sz))
        assert not pitch.regular(sz, v, Plan(v, 2, 0.56, (55,)).boxes(sz))


def check(p, size, levels):
    return {m: pitch.decide_regions(p, size, 0.95, levels, 19, m) for m in pitch.METHODS}


def test_no_threshold_ties():
    assert not any(
        check(Plan(1, 2, 0.975, (48,)), (96, 96), [(3, None)] * 2)[m] for m in ("margin", "pitch")
    )
    assert not any(check(Plan(0, 2, 0.5, (100,)), (200, 100), [(3, None)] * 2).values())
    assert pitch.cutoff(0.95, (250, 100), False, "pitch") == 0.95
    assert check(Plan(0, 2, 0.61, (100,)), (200, 100), [(22, 13)] * 2) == dict(
        checked=False, margin=False, resolution=False, pitch=True
    )
    assert not any(check(Plan(0, 2, 0.99, (94,)), (96, 96), [(24, 10)] * 2).values())
    with pytest.raises(ValueError):
        check(Plan(0, 2, 0.99, (94,)), (200, 100), [(2, None)])


def test_no_blank():
    white = Image.new("RGBA", (96, 96), "white")
    assert pitch.inspect_region(white, (0, 0, 96, 96), 19, True) == (None, None)
    g = np.tile([0, 255], (96, 48)).astype("uint8")
    p = Image.fromarray(g).convert("RGBA")
    assert pitch.inspect_region(p, (0, 0, 96, 96), 19, True) == (95, None)
    g[:48, :] = 255
    p = Image.fromarray(g).convert("RGBA")
    assert pitch.inspect_region(p, (0, 0, 96, 96), 19, True) == (95, 1)
    assert pitch.inspect_region(p, (0, 0, 96, 96), 19, False) == (95, None)


def test_boundaries():
    p = Plan(0, 2, 0.51, (124,))
    assert pitch.regular((249, 100), 0, p.boxes((249, 100)))
    assert not pitch.regular((250, 100), 0, p.boxes((250, 100)))
    assert not pitch.decide_regions(Plan(-1, 0, 0, ()), (20, 20), 0.95, (), 19, "pitch")
    with pytest.raises(ValueError):
        pitch.cutoff(0.97, (80, 80), True, "oracle")
