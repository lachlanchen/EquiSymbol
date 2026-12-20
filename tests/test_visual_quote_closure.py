"""Physical quotation replay is independent of the proposal path."""

import io
import zipfile
import pytest
import numpy as np
from PIL import Image
from research.visual_quote import closure, read


@pytest.mark.parametrize("shape", [(2, 6), (7, 4), (8, 11), (24, 32)])
def test_matching_pixels(shape):
    rng = np.random.default_rng(78)
    image = Image.frombytes("RGB", (99, 152), rng.bytes(99 * 152 * 3))
    fp = io.BytesIO()
    raw = io.BytesIO()
    probs = rng.uniform(size=shape)
    store = probs / probs.sum()
    seen = set()
    with zipfile.ZipFile(raw, "w") as z:
        pred = read.store(image, store, fp, z, seen)
        twin = read.store(image, store, fp, z, seen)
    assert len(seen) == 1
    with zipfile.ZipFile(raw) as z:
        fp.seek(0)
        for out in (pred, twin):
            got = closure.verify(out, image, shape, z, fp)
            np.testing.assert_array_equal(got, store.astype("<f4"))
        fp.seek(0)
        with pytest.raises(ValueError, match="wrong visual"):
            closure.verify({**pred, "box": [0, 0, 1, 1]}, image, shape, z, fp)
        fp.seek(0)
        with pytest.raises(ValueError, match="differs"):
            closure.verify(pred, Image.new("RGB", image.size), shape, z, fp)
        fp.seek(0)
        fp.write(b"\x01\x02\x03\x04")
        fp.seek(0)
        with pytest.raises(ValueError, match="probabilities"):
            closure.verify(pred, image, shape, z, fp)
