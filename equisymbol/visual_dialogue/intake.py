"""Shared picture intake for the browser and the local reader.

Keep ordinary images at original resolution. When a full sheet cannot fit
inside the carrier, save a reversible view of the *model samples*. A second
projection has to recover every sample before we accept the view. No text or
recognised box supplies an input ID.
"""

from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageOps
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from . import ink, mixed, print_page, prompt, reading, sheet


def _open(raw):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= sheet.MAX_BYTES:
        raise ValueError("Use one JPEG, PNG or WebP up to 32 MiB")
    try:
        pic = Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP"))
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Expected a readable JPEG, PNG or WebP") from exc
    if (
        getattr(pic, "n_frames", 1) != 1
        or pic.width * pic.height > sheet.MAX_SHEET
        or max(pic.size) > 16384
        or min(pic.size) < 1
    ):
        pic.close()
        raise ValueError(
            "Use a still image up to 48 megapixels and 16,384 pixels on each side"
        )
    return pic


def take(value, model, camera, *, page=False):
    """An oversized single picture has a different budget from an inline one."""
    if isinstance(value, bytes):
        with _open(value) as pic:
            if pic.width * pic.height > ink.MAX_PIXELS:
                rgba = ImageOps.exif_transpose(pic).convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
                projected = sheet.compact(
                    model.proc, image, prompt.PAGE if page else prompt.ASK
                )
                value = reading.png(projected)
    return print_page.take(value, model.detector, camera)


def _foreign(item):
    """Account for existing anonymous pictures when allocating the inline budget."""
    if isinstance(item, reading.Input):
        item = item.glyphs
    if isinstance(item, Glyph):
        return int(lexicon().known(item) is None)
    if isinstance(item, Folio):
        bank = lexicon()
        return sum(bank.known(cell) is None for cell in item.cells)
    return 0


def splice(proc, *parts):
    """Keep the original order and let the ordinary glyph reader choose its route."""
    parts = tuple(
        reading.take(p) if isinstance(p, reading.Carrier) else p for p in parts
    )
    images = [i for i, p in enumerate(parts) if isinstance(p, bytes)]
    if not images:
        return mixed.splice(*parts)
    prepared = list(parts)
    # Resolve small images first. A small picture that happens to be an
    # exact alphabet cell doesn't spend one of the vision allocations.
    pending = []
    for i in images:
        with _open(parts[i]) as pic:
            large = pic.width * pic.height > min(
                sheet.RAW_INLINE, 22_000_000 // mixed.LARGEST
            )
        if large:
            pending.append(i)
        else:
            prepared[i] = Glyph.from_image(ink.photo(parts[i]))
    if pending:
        count = len(pending) + sum(_foreign(item) for item in prepared)
        if count > mixed.LARGEST:
            # Preserve the existing whole-strip path for small enough total ink.
            return mixed.splice(*prepared)
        for i in pending:
            prepared[i] = sheet.inline(proc, parts[i], n=count)
    return mixed.splice(*prepared)
