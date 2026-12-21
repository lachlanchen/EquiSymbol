"""Track a complete paper cell by its response to a local contrast change."""

from functools import lru_cache
import math
from PIL import Image
from equisymbol.visual_dialogue import ink, spot_ink
from radial.stream_folio import Folio, Glyph
from research.visible_subject.companions import centre, response


@lru_cache(maxsize=128)
def square(width, height, shade):
    return Glyph.from_image(Image.new("L", (width, height), shade))


def replace(folio, at, shade):
    cells = list(folio.cells)
    old = cells[at]
    cells[at] = square(old.width, old.height, shade)
    return Folio(tuple(cells))


def render(line, at, serif, damage):
    clusters = ink.CLUSTERS.findall(line)
    edges = {x.start(): i for i, x in enumerate(ink.CLUSTERS.finditer(line))}
    view = ink.typeset(line, serif)
    assert "".join(clusters) == line and len(clusters) == len(view)
    original = ink.snapshot(view, damage=damage)
    spot_ink.sample(original)
    centres = []
    for index in at:
        j = edges[index]
        assert clusters[j] == line[index] and not clusters[j].isspace()
        a, b = (ink.snapshot(replace(view, j, v), damage=damage) for v in (0, 254))
        assert a.size == b.size == original.size
        x, y = centre(response(a, b))
        assert 0 <= x < a.width and 0 <= y < a.height
        centres.append([x, y])
    if len(centres) > 1:
        assert len(centres) == 2 and math.dist(*centres) > 16
    return original, centres


def fill(frame, names):
    places = tuple(frame.index(slot) for slot in "@#"[: len(names)])
    assert len(places) == len(names) and len(set(places)) == len(places)
    assert tuple(sorted(places)) == places
    line = list(frame)
    for i, c in zip(places, names, strict=True):
        assert len(c) == 1
        line[i] = c
    line = "".join(line)
    assert "@" not in line and "#" not in line
    return line, places
