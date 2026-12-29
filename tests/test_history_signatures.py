"""The roster and the optical index use different preimages for a picture."""

from hashlib import sha256
import pytest
from PIL import Image
from research.history_inquiry.seal import authenticate, reservation


def test_both_signatures_cover_entire_page():
    pic = Image.new("L", (7, 9), 238)
    body = pic.tobytes()
    a = dict(
        size=[7, 9],
        raster=sha256(b"(7, 9)\0" + body).hexdigest(),
        png=sha256(reservation.encode(pic)).hexdigest(),
    )
    b = dict(raster=sha256(b"L/7/9/" + body).hexdigest())
    assert a["raster"] != b["raster"]
    authenticate(pic, a, b)
    for invalid in (
        a | {"raster": b["raster"]},
        a | {"png": b["raster"]},
        a | {"size": [9, 7]},
    ):
        with pytest.raises(AssertionError):
            authenticate(pic, invalid, b)
    with pytest.raises(AssertionError):
        authenticate(pic, a, dict(raster=a["raster"]))
    pic.putpixel((6, 8), 237)
    with pytest.raises(AssertionError):
        authenticate(pic, a, b)
