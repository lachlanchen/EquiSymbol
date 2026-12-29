"""Compare the two independent pixel scorers on subpixel addresses, gaps and shading."""

from io import BytesIO
from PIL import Image
import numpy as np

from research.paper_margin.check import Observed
from research.paper_margin.grade import Pixels
from research.paper_margin.study import padded


def test_pixel_complement_includes_unclaimed_ink():
    page = Image.new("L", (8, 3), 160)
    layout = [[2, 0, 4, 3], [4, 0, 6, 3]]
    x = Pixels(page, layout, "ab")
    assert x.observe([(0, 0, 4, 3)], [(0, 1)]) == dict(
        area=12, sent=12, ink=[(6, 6)], faithful=0
    )
    assert x.observe([(2, 0, 4, 3), (3, 1, 4, 3)], [(0, 1)]) == dict(
        area=6, sent=6, ink=[(6, 6)], faithful=1
    )
    assert not x.observe([], [(0, 1)])["faithful"]


def test_disjoint_recount_non_integer_centres():
    layout = [
        [0.3, 0.5, 10.5, 11.5],
        [10.5, 0.5, 19.7, 11.5],
        [19.7, 0.5, 37.7, 11.5],
        [0.3, 11.5, 16.5, 24],
    ]
    rng = np.random.default_rng(85)
    for _ in range(64):
        page = rng.integers(0, 256, (25, 40, 3), dtype=np.uint8)
        p = Image.fromarray(page)
        cells = Pixels(p, layout, "w we")
        alt = [(0, 1), (2, 4)]
        check = Observed(page, "w we", layout, alt)
        for boxes in (
            [],
            [(0, 0, 10, 11)],
            [(3, 0, 12, 9), (0, 10, 17, 19)],
            [(0, 0, 40, 25)],
        ):
            check.check(boxes, cells.observe(boxes, alt))


def test_jpeg_source_does_not_recompress():
    canvas = Image.new("RGB", (211, 40), (240, 111, 91))
    out = BytesIO()
    canvas.save(out, format="JPEG")
    with Image.open(BytesIO(padded(out.getvalue()))) as modified, Image.open(
        BytesIO(out.getvalue())
    ) as source:
        assert modified.size == (341, 80)
        assert source.tobytes() == modified.crop((39, 23, 250, 63)).tobytes()
