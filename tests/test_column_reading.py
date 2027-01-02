"""Layout and alignment tests on authored line drawings and printed paragraphs."""

from types import SimpleNamespace
from itertools import product
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np
import pytest

from equisymbol.column_reading import partition, scan
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Folio, Glyph


def sample(two=True, title=True):
    page = Image.new("RGBA", (608, 228), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    if title:
        draw.text(
            (18, 10),
            "Three ships were delayed at the entrance to the port",
            font=font,
            fill="black",
        )
    for i, line in enumerate(
        (
            "Several ships are late.",
            "The first will unload at",
            "the eastern pier.",
            "The second is nearby.",
        )
    ):
        draw.text(
            (18, 48 + 38 * i),
            line if two else "Many ships remain in the harbour this morning.",
            fill="black",
            font=font,
        )
    if two:
        for i, line in enumerate(
            ("The last ship", "cannot dock today.", "Stand by for news.")
        ):
            draw.text((335, 50 + 44 * i), line, font=font, fill="black")
    return page


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("title", [False, True])
def test_complete_partition(inverted, title):
    im = sample(title=title)
    if inverted:
        im = ImageOps.invert(im.convert("RGB"))
    found = partition.inspect(im)
    assert [x.role for x in found.regions] == (["above"] if title else []) + [
        "left",
        "right",
    ]
    mid = found.regions[-1].box[0]
    assert 250 <= mid <= 335
    if title:
        assert found.regions[0].box[-1] in range(30, 53)
    match = Image.new(im.mode, im.size)
    for region in found.regions:
        match.paste(im.crop(region.box), region.box)
    assert im.tobytes() == match.tobytes()
    assert len(partition.inspect(sample(two=False, title=title)).regions) == 1


def test_small_paragraph_and_blank():
    for im in [Image.new("L", (61, 27)), Image.new("RGB", (4, 12), "white")]:
        assert len(partition.inspect(im).regions) == 1
    with pytest.raises(ValueError):
        partition.Plan((partition.Region((0, 0, 5, 2), "all"),), 1, None, 1).validate(
            12, 6
        )
    with pytest.raises(ValueError):
        partition.Plan(
            (
                partition.Region((0, 0, 10, 6), "one"),
                partition.Region((8, 0, 10, 6), "two"),
            ),
            1,
            None,
            1,
        ).validate(12, 6)


def test_enumerate_gaps():
    for a in product([0, 1], repeat=7):
        for d in range(4):
            runs = partition.bands(np.asarray(a), d)
            assert all(a[x] and a[y - 1] for x, y in runs)
            assert all(i - b > d for (_, b), (i, _) in zip(runs, runs[1:]))
            assert all(any(x <= i < y for x, y in runs) for i, v in enumerate(a) if v)


def test_original_capsule_uses_rectangle():
    im = sample()
    rect = (20, 20, 130, 60)
    f = Folio((Glyph.from_image(im.crop(rect)),))
    result = SimpleNamespace(eqr=PairedStrip(f, f).eqr)
    scan.verify(im, result, [rect])
    assert scan.centers([rect, None]) == [[75, 40], None]
    with pytest.raises(ValueError):
        scan.verify(im, result, [(21, 21, 131, 61)])
