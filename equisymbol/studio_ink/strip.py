"""A reusable portion of the model interface. No text reconstruction."""

from equisymbol.letter_parts.port import show_pair
from equisymbol.paired_stream import PairedStrip


def interval(raw, start, stop):
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (start, stop)):
        raise ValueError("Select whole glyphs")
    strip = PairedStrip.loads(raw).select(start, stop)
    result = show_pair(strip.eqr, "selection", None)
    if PairedStrip.loads(result.eqr) != strip:
        raise ValueError("The selected glyphs changed on export")
    return result


def with_drawings(text, images):
    """Insert one or more literal pictures at numbered positions in typed text."""
    import re
    from PIL import Image, ImageOps
    from radial.stream_folio import Glyph, Folio
    from equisymbol.letter_parts import alphabet, marks

    if not isinstance(text, str) or not 1 <= len(images) <= 8:
        raise ValueError("Attach up to eight drawings to a typed field")
    line = alphabet.tidy(text)
    letters = marks.palette().typed(line).original.cells
    figures = []
    for im in images:
        if not isinstance(im, Image.Image) or max(im.size) > 512:
            raise ValueError("An inline drawing can be at most 512 pixels per side")
        figures.append(Glyph.from_image(ImageOps.exif_transpose(im)))
    used = set()
    cells = []
    prev = 0
    for found in re.finditer(r"\{([1-8])\}", line):
        j = int(found[1]) - 1
        if j >= len(figures):
            raise ValueError("A numbered position is missing a drawing")
        used.add(j)
        cells.extend(letters[prev : found.start()])
        cells.append(figures[j])
        prev = found.end()
    if len(used) != len(figures):
        raise ValueError("Give every drawing a numbered place, starting with {1}")
    cells.extend(letters[prev:])
    if sum(c.width * c.height for c in cells) > 3_000_000:
        raise ValueError("Reduce the total picture size")
    strip = Folio(tuple(cells))
    return PairedStrip(strip, strip).eqr
