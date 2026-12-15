"""A fixed optical view for comparing isolated glyphs without text labels.

The 32-pixel measurement is disposable. The original RGBA is the carrier.
"""

from __future__ import annotations

from PIL import Image, ImageOps
from ..stream_folio import Glyph

SIDE = 32
FRAME = 28
AREA = SIDE * SIDE


def normalize(ink: Image.Image) -> bytes | None:
    """Return one dark-on-white impression as 0 for background, 255 for ink.

    Here the input is an L mask (255 for foreground). A high-alpha foreground
    box avoids giving a one-pixel antialias fringe control of the scale.
    """
    if ink.mode != "L" or not 0 < ink.width * ink.height <= 4194304:
        raise ValueError("Use one luminance mask of at most four megapixels")
    low, high = ink.getextrema()
    if high - low < 8 and low > 0:
        return None
    if high < 8:
        return None
    threshold = max(1, low + (high - low) // 5)
    box = ink.point(tuple(0 if j < threshold else 255 for j in range(256))).getbbox()
    if box is None:
        return None
    cut = ink.crop(box)
    scale = max(cut.size)
    size = tuple(max(1, (x * FRAME + scale // 2) // scale) for x in cut.size)
    sample = cut.resize(size, Image.Resampling.LANCZOS)
    sample = ImageOps.autocontrast(sample)
    if not sample.getbbox():
        return None
    cell = Image.new("L", (SIDE, SIDE))
    cell.paste(sample, ((SIDE - size[0]) // 2, (SIDE - size[1]) // 2))
    return cell.tobytes()


def mask(glyph: Glyph) -> bytes | None:
    """Use visual contrast after compositing on white. Empty marks stay absent."""
    if not isinstance(glyph, Glyph):
        raise TypeError("Expected an original glyph, without recoding")
    if glyph.width * glyph.height > 4194304:
        raise ValueError("Crop one glyph before measurement")
    source = glyph.original()
    return normalize(
        ImageOps.invert(
            Image.alpha_composite(Image.new("RGBA", source.size, "white"), source).convert("L")
        )
    )


def picture(sample: bytes) -> Glyph:
    """Present a normalized key as a new anonymous picture for matching fixtures."""
    if len(sample) != AREA:
        raise ValueError("Expected a 32 by 32 mask")
    return Glyph.from_image(ImageOps.invert(Image.frombytes("L", (SIDE, SIDE), sample)).convert("RGBA"))
