"""Use a registration colour only in a second print for locating the labelled cell."""

import math
from PIL import Image, ImageChops
from radial.stream_folio import Glyph, png
from equisymbol.visual_dialogue import ink

MARK = "○"


def printed(frame, h, serif=False, width=928):
    assert len(h) == 1 and frame.count(MARK) == 1
    text = frame.replace(MARK, h)
    p = ink.typeset(text, serif)
    idx = frame.index(MARK)
    g = ink.letter(h, serif)
    assert p.cells[idx] == g
    clean = ink.compose(p, width)
    locator = Glyph.from_image(Image.new("RGB", (g.width, g.height), (255, 0, 0)))
    items = ink.Folio(p.cells[:idx] + (locator,) + p.cells[idx + 1 :])
    aux = ink.compose(items, width)
    assert aux.size == clean.size
    box = ImageChops.difference(aux.getchannel("R"), aux.getchannel("G")).getbbox()
    assert (
        box
        and clean.crop(box).tobytes()
        == ink.shape(g.width, g.height, g.rgba)[0].tobytes()
    )
    return text, clean, box


def photograph(clean, box, damage):
    x0, y0, x1, y1 = box
    x, y = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    if not damage:
        return clean, (x, y)
    im = ink.snapshot(png(clean), damage=damage)
    a = math.radians((1 - 2 * (damage % 2)) * (0.35 + 0.14 * (damage % 6)))
    u, v = x - clean.width / 2, y - clean.height / 2
    return im, (
        im.width / 2 + math.cos(a) * u + math.sin(a) * v,
        im.height / 2 - math.sin(a) * u + math.cos(a) * v,
    )
