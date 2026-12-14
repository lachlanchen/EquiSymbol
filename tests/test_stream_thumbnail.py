from dataclasses import replace

import numpy as np
import pytest

from radial.stream_folio import Glyph
from radial.stream_reading_pixels import glyph_views, coarse
from radial.stream_thumbnail import Thumbnail


def cases():
    rng = np.random.default_rng(8122901)
    for side in [1, 2, 3, 10, 16, 31, 32, 33, 35, 39, 40, 41, 48, 71, 128, 129]:
        for w, h in [(side, side), (side, max(1, side // 2)), (1, side), (side, 1)]:
            for n in range(5):
                rgba = rng.integers(0, 256, (h, w, 4), dtype="u1")
                if n == 1:
                    rgba[:, :, 3] = 255
                if n == 2:
                    rgba[:] = [127, 127, 127, 128]
                if n == 3:
                    rgba[:, :, :3] //= 1 + side
                if n == 4:
                    rgba[:, :, :3] = 255 - (rgba[:, :, :3] // (1 + side))
                yield Glyph(w, h, rgba.tobytes())


def test_corners_colours_and_thin_images():
    inputs = list(cases())
    native, slow = Thumbnail(compiled=True), Thumbnail(compiled=False)
    target = slow(inputs)
    y = native(inputs)
    assert y.dtype == np.uint8
    np.testing.assert_array_equal(target, y)
    check = inputs[100:162]
    np.testing.assert_array_equal(
        y[100:162], coarse(np.stack([glyph_views(g)[0] for g in check])).reshape(-1, 256)
    )
    np.testing.assert_array_equal(y, native([replace(g, text="月", suggested="王") for g in inputs]))


def test_reject_bad_length_and_number():
    thumb = Thumbnail(compiled=True)
    for dims in [(1, 1, 0), (1, 1, 2), (2, 1, 1), (1, 1, 1.0), (1, True, 1), (1000000, 1, 2)]:
        with pytest.raises(ValueError):
            thumb.group(bytes(4), *dims)
    with pytest.raises(TypeError):
        thumb([None])
    with pytest.raises(ValueError):
        thumb([])


def test_exact_transparency_and_multiple_groups():
    t = Thumbnail()
    a = Glyph(32, 32, bytes([127, 0, 255, 0]) * 1024)
    b = Glyph(33, 33, bytes([255, 255, 255, 255]) * 1089)
    assert not t([a, b] * 1100).any()
