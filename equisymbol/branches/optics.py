"""Find fields and preserve page coordinates without a token or character pass."""

from dataclasses import dataclass
import numpy as np
from PIL import Image
import torch

from equisymbol.ink_span import camera


class Unreadable(ValueError):
    """An addressed reading failure is counted as such."""


@dataclass
class Scan:
    bands: tuple
    cells: tuple
    widths: tuple
    vectors: torch.Tensor


def fields(gray):
    """Group the contiguous printed lines between full-width gutters."""
    rows = camera.line_array(gray)
    covered = rows.any((1, 2)).astype(np.int8)
    edges = np.diff(np.pad(covered, (1, 1)))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return tuple((32 * int(i), 32 * int(j)) for i, j in zip(starts, ends, strict=True))


def read_scan(eye, page):
    gray = camera.gray(page)
    bands = fields(gray)
    if not 4 <= len(bands) <= 8:
        raise Unreadable("layout")
    boxes, query = camera.geometry(eye, gray, False)
    if query is None:
        raise Unreadable("empty")
    offset = 0
    pieces = []
    for start, end in bands:
        begin = offset
        while offset < len(boxes) and boxes[offset][1] < end:
            assert boxes[offset][1] >= start
            offset += 1
        region = boxes[begin:offset]
        lines = {item[1] for item in region}
        if not region or len(lines) * 32 != end - start:
            raise Unreadable("lost_line")
        pieces.append(tuple(tuple(map(int, b)) for b in region))
    n = tuple(len(x) for x in pieces)
    assert offset == len(query) == len(boxes) == sum(n)
    if sum(n) + 3 + 2 * (len(n) - 2) > 512:
        raise Unreadable("overflow")
    return Scan(bands, tuple(pieces), n, query)


def project(eye, language, queries):
    """Use a distribution over physical states, including uncertain marks."""
    return torch.cat(
        [eye.eye.read(z) @ language.directions for z in queries.split(512)]
    )


def boxes_image(page, boxes):
    if not isinstance(page, Image.Image) or not boxes:
        raise ValueError("A nonempty image and list of mark addresses are required")
    from radial.stream_folio import Glyph, Folio

    return Folio(tuple(Glyph.from_image(page.crop(box)) for box in boxes))
