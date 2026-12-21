from io import BytesIO
import numpy as np
from PIL import Image
import pytest
from equisymbol import read_region as api, answer_with_region as old


def test_mask_different_from_half():
    p = np.array([[0.7, 0.45], [0.4, 0.01]])
    mask = api.e.estimated(np.ones_like(p), p)
    assert not np.array_equal(mask, p >= 0.5)
    image = Image.new("RGB", (8, 6), (255, 192, 241))
    meta, data = old.pack_selection(image, api.Surface(p, mask), "p")
    pixels = np.asarray(Image.open(BytesIO(data["mask.png"]))) > 0
    assert np.array_equal(api.r.expand(mask, image.size), pixels)
    assert meta["area"] == pixels.sum()


def test_no_implicit_head():
    with pytest.raises(ValueError):
        api.head("after")
    assert api.head("pooled_ratio") == "pooled_area"
    assert api.head("relative_cost") == "relative_cost"
