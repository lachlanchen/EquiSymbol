"""Source-coordinate tests on unlabelled bitmaps."""

import numpy as np
import pytest
from PIL import Image
from equisymbol.camera_intervals import source_cuts, recut
from equisymbol.ink_span.camera import Sequence
from research.source_cuts.grade import possible
from research.source_cuts.collect import compare


def test_colour_tails_without_resampling():
    rgb = np.full((7, 27, 3), 255, np.uint8)
    rgb[2:5, 0:5, 1] = 0
    rgb[2:6, 5, 0] = 254
    rgb[1:4, 12:16, :] = 3
    rgb[4:7, 23:, 2] = 254
    pix = Image.fromarray(rgb)
    old = [(2, 0, 4, 7), (11, 0, 17, 7), (16, 0, 24, 7)]
    assert source_cuts(pix, old) == [(0, 0, 6, 7), (12, 0, 16, 7), (23, 0, 27, 7)]
    seq = Sequence(old, object(), object(), object())
    out = recut(pix, seq)
    assert out.boxes != old and seq.boxes == old
    assert (
        out.vectors is seq.vectors
        and out.layout is seq.layout
        and out.reliability is seq.reliability
    )


def test_empty_and_malformed():
    a = Image.new("RGBA", (22, 3), (211, 0, 0, 0))
    old = [(1, 0, 7, 3)]
    assert source_cuts(a, old) == old and source_cuts(a, []) == []
    with pytest.raises(ValueError):
        source_cuts(a, [(1, 0, 23, 3)])


def test_partition_and_bound_for_projected_peaks():
    rng = np.random.default_rng(818)
    for w in (3, 16, 29, 64, 103):
        for n in range(1, w + 1, max(1, w // 10)):
            gray = rng.choice([0, 253, 255], (6, w)).astype(np.uint8)
            photo = Image.fromarray(gray)
            guess = sorted(rng.integers(w, size=n))
            boxes = source_cuts(photo, [(x, 0, x + 1, 6) for x in guess])
            assert len(boxes) == n
            covered = np.zeros_like(gray, dtype=int)
            for x, y, u, v in boxes:
                assert 0 <= x < u <= w
                covered[y:v, x:u] += 1
            assert covered.max() <= 1 and (covered[gray < 255] == 1).all()


def test_alternate_tally():
    rgb = np.zeros((4, 132, 3), np.uint8)
    rec = dict(status="complete", passage=[(x, 0, x + 1, 4) for x in range(132)])
    for end in (125, 128, 129, 130):
        target = np.zeros((4, 132), bool)
        target[:, 1 : end + 1] = True
        assert possible(target, rgb, rec) == (end <= 128)
        target[1, 2] = False
        assert not possible(target, rgb, rec)
    target[:] = False
    target[:, 33:36] = True
    assert possible(target, rgb, rec)
    target[:, 38:41] = True
    assert not possible(target, rgb, rec)


def test_equality_guard():
    p = dict(
        status="complete", span=[0, 1], cuts=None, passage=[1], question=[1], score=0.25
    )
    old = dict(response=p, eqg="q", png="p")
    new = dict(response=dict(p, score=0.125, passage=[2]), eqg="g", png="n")
    assert compare("sans", old, new) == 0.125
    with pytest.raises(AssertionError):
        compare("reference", old, new)
    with pytest.raises(AssertionError):
        compare("ming", old, dict(new, response=dict(p, span=[0, 2])))
