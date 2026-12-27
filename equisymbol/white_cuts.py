"""Lossless projection cuts for readers that use the complete page.

The contracted input is an oriented RGB plane, with transparency on white.
A projection proposes boundaries. Only exact white is discarded. These are
visual groups, not recognized words. Use the trained detector for a word task.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageOps

from radial.stream_folio import Glyph
from . import language
from .visual_dialogue import fragment_page as tape, layout, ink, exchange

SIDE = 2000  # At most four million pixels in any one transmitted glyph.
ROWS = 64  # Leaves at least 64 pieces per band under the 4096-mark cap.


def intervals(projection, transverse, capacity, *, gap=1):
    """Choose cuts over the available budget, longest first, stable spatial ties."""
    n = len(projection)
    ends = list(range(0, n, SIDE)) + [n]
    free = capacity - len(ends) + 1
    if n < 1 or free < 0 or transverse < 1 or gap < 1:
        raise ValueError("No legal division of the projection")
    choices = []
    for a, b in zip(ends, ends[1:]):
        # Only interior gaps count. Mandatory splits are never removed.
        used = np.flatnonzero(projection[a:b])
        widths = np.diff(used) - 1
        for i in np.flatnonzero(widths >= gap):
            w = int(widths[i])
            benefit = 4 * w * transverse - tape.CHARGE
            if benefit > 0:
                cut = a + int(used[i]) + 1 + w // 2
                choices.append((-benefit, cut))
    ends.extend(p for _, p in sorted(choices)[:free])
    ends.sort()
    return tuple(zip(ends, ends[1:]))


def split(image: Image.Image) -> tape.Stream:
    """A disjoint, left to right partition with the original RGB samples."""
    layout.checked_image(image)
    w, h = image.size
    # Thresholds influence patch boundaries only. Even 254 in just one
    # channel survives the white-edge trim below.
    _, contrast = cv2.threshold(
        np.asarray(image.convert("L")), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    bands = intervals(contrast.max(1), w, ROWS, gap=3)
    red, green, blue = image.split()
    mask = ImageOps.invert(ImageChops.darker(red, ImageChops.darker(green, blue)))
    places, marks = [], []
    for j, (t, b) in enumerate(bands):
        pieces = intervals(contrast[t:b].max(0), b - t, layout.LIMIT // len(bands))
        for left, r in pieces:
            bounds = mask.crop((left, t, r, b)).getbbox()
            if bounds is None:
                continue
            a, y, q, z = bounds
            box = (left + a, t + y, left + q, t + z)
            places.append(layout.Place(box, j, 0.0))
            marks.append(Glyph.from_image(image.crop(box)))
    return tape.Stream((w, h), tuple(places), (), tuple(marks))


def photograph(data: bytes | Path | Image.Image) -> language.Source:
    """Return the existing portable Source. Only use its complete visual view."""
    if isinstance(data, Path):
        data = exchange.raw(data, 32 << 20)
    if isinstance(data, Image.Image):
        data = language.png(data)
    if not isinstance(data, bytes):
        raise TypeError("Supply an image file, bytes or Pillow image")
    image = ink.photo(data)
    source = language.see(split(image))
    view = source.image
    if (
        view.mode != image.mode
        or view.size != image.size
        or view.tobytes() != image.tobytes()
    ):
        raise ArithmeticError("The restored stream differs from its source")
    return source


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument(
        "--out", type=Path, required=True, help="New directory for the portable input"
    )
    p.add_argument(
        "--quote",
        type=Path,
        help="Also read a request for atlas drawings into another new directory",
    )
    args = p.parse_args(argv)
    if args.quote is not None and (
        args.quote.exists() or args.out.resolve() == args.quote.resolve()
    ):
        p.error("Choose two different new output directories")
    cv2.setNumThreads(1)
    source = photograph(args.image)
    source.save(args.out)
    if language.Source.open(args.out) != source:
        raise ArithmeticError("The saved stream has changed")
    summary = dict(
        picture=source.image.size,
        marks=len(source.glyphs),
        bytes=sum(map(len, source.files.values())),
    )
    if args.quote:
        import torch
        from .point_and_read import Quotes

        torch.set_num_threads(1)
        reply = Quotes().ask(source)
        reply.save(args.quote)
        summary.update(status=reply.report["status"], stop=reply.stop)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
