from collections import Counter
from zipfile import ZipFile
from io import BytesIO

import numpy as np
from PIL import Image

from research.emit_stream_plates import project, evaluate, verify_images
from research.grade_stream_plates import check, bootstrap, scale, BOOKS
from radial.stream_plate import Item


def test_rotation_keeps_half_open_boundaries():
    raw = np.zeros((20, 40))
    raw[4:12, 16:38] = 1
    for t in range(-4, 5):
        ys, xs = np.where(np.rot90(raw, -t))
        rect = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
        assert project([rect], (40, 20), 0, t) == [[16, 4, 38, 12]]
    assert project([[0, 0, 10, 10]], (40, 20), -1, 0) == [[0, 0, 11, 10]]


def test_transport_uses_exact_source_ink():
    class Mock:
        def read(self, im):
            return [Item(0.8, "column", (2, 44, 20, 50)), Item(0.7, "box", (10, 22, 15, 30))]

    buf = BytesIO()
    pic = Image.fromarray(np.random.default_rng(222).integers(0, 256, (65, 42, 3), "u1"))
    with ZipFile(buf, "w") as z:
        held = evaluate(dict(id="x", png="a", part="test", book="b"), pic, Mock(), z, set())
    with ZipFile(buf) as z:
        assert verify_images(held, pic, z) == 2
    assert scale(held, (84, 130)) == [[4, 88, 40, 100], [20, 44, 30, 60]]
    assert check([dict(box=[2, 44, 20, 50])], [[11, 44, 20, 50]]) == 1
    assert check([dict(box=[2, 44, 20, 50])], [[11, 44, 20, 49]]) == 0


def test_complete_page_bootstrap():
    records = [
        dict(
            book=b,
            sensor=Counter(marks=3, items=3, match=2),
            camera=Counter(marks=3, items=3, match=1),
            exchange=Counter(marks=3, items=2, match=0),
        )
        for b in BOOKS
        for i in range(3)
    ]
    p = bootstrap(records)
    assert p["camera"] == [1 / 3, 1 / 3] and p["exchange"] == [2 / 3, 2 / 3]
