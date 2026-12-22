from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from PIL import Image, ImageDraw

from equisymbol.visual_dialogue.positioned import Paragraph, assign, shape
from radial.stream_folio import Folio, Glyph
from radial.stream_shaping import UnavailableOutline


def test_minimax_rounding():
    samples = np.array(
        list(product(range(10), range(7), range(7), range(7))), np.uint8
    ).T
    totals = samples[1:].astype(np.int64).sum(0)
    use = totals > 0
    target = samples[:1, use]
    q = totals[use]
    layers = samples[1:, use]
    p, _ = assign(target, [((0, 0, len(q), 1), v[None, :]) for v in layers])
    got = np.stack([255 - g.pixels()[0, :, 0] for g in p.ink.cells]).astype(np.int64)
    assert np.array_equal(got.sum(0), target[0]) and not got[layers == 0].any()
    err = got.cumsum(0) * q - layers.cumsum(0).astype(np.int64) * target
    assert (2 * abs(err) <= q).all()
    # A 1/2 tie witnesses the uniform sharp bound.
    assert (2 * abs(err) == q).any()


def test_reject_orphan():
    z = np.zeros((1, 1), np.uint8)
    with pytest.raises(UnavailableOutline):
        assign(z + 1, [((0, 0, 1, 1), z)])


def test_mixed_runs():
    a, b = shape("متى يغلق المتجر؟ 09:00")
    assert b["rtl"] > 0 and b["joins"] > 0
    # strip_labels also drops all boxes. Reattach only visual positions.
    anonymous = a.ink.strip_labels()
    assert a.ink.fingerprint == anonymous.fingerprint
    remade = Folio(
        tuple(
            replace(cell, box=parent.box)
            for cell, parent in zip(anonymous.cells, a.ink.cells, strict=True)
        )
    )
    assert replace(a, ink=remade).image().tobytes() == a.image().tobytes()
    assert all(g.text is None and g.suggested is None for g in a.ink.cells)
    # An unknown visual symbol survives the same physical route.
    g = Image.new("L", (12, 19), 255)
    ImageDraw.Draw(g).ellipse((1, 2, 8, 13), fill=0)
    z = Glyph.from_image(g, box=(0, 0, 12, 19))
    packet = Paragraph(Folio((z,)), 12, 19)
    assert np.array_equal(g, packet.image().convert("L"))
    with pytest.raises(ValueError):
        replace(packet, ink=Folio((z, z))).image()


@pytest.mark.parametrize(
    "text",
    [
        "བོད་ཡིག",
        "가나다",
        "入口はどこですか？",
        "Пример вопроса",
        "ราคาเท่าไหร่",
        "Đây là cửa hiệu",
        "crème brûlée",
        "Città",
        "Straße",
        "東京 " * 36,
        "A\N{COMBINING ACUTE ACCENT}",
    ],
)
def test_whole_paragraph(text):
    a, b = shape(text)
    assert len(a.ink) <= len(text)
    assert a.image().size == (a.width, a.height)
    assert a.fingerprint == shape(text)[0].fingerprint
