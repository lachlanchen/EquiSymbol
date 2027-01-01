"""Match unnamed, repeating signs by their observed strokes.

Each call is local to the two images. No typeface, class list or dictionary is
needed. Preserve every matching index in reading order.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from struct import pack
from PIL import Image, ImageChops

ORDER = ("trim", "byte16", "bit16", "bit8")


def shape(ink):
    """Encode a foreground-bright 8-bit crop with its dimensions."""
    if ink.mode != "L" or max(ink.size) > 65535:
        raise ValueError("Expected one grayscale ink cell")
    return pack("<HH", *ink.size) + ink.tobytes()


def trim(ink):
    box = ink.getbbox()
    return ink.crop(box) if box is not None else Image.new("L", (1, 1))


def _grid(w, h, raw):
    im = Image.frombytes("L", (w, h), raw)
    if not im.getbbox():
        return (None,) * len(ORDER)
    px = im.resize((16, 16), resample=Image.Resampling.BOX)
    small = im.resize((8, 8), resample=Image.Resampling.BOX)

    def binary(image):
        packed = image.convert("1", dither=Image.Dither.NONE)
        return packed.tobytes() if packed.getbbox() is not None else None

    return shape(im), px.tobytes() if px.getbbox() else None, binary(px), binary(small)


def keys(ink):
    """Return four immutable signatures. A mark with no visible ink has no key."""
    if ink.mode != "L":
        raise ValueError("Expected unsigned eight-bit ink")
    crop = trim(ink)
    return _grid(*crop.size, crop.tobytes())


def index(page, questions):
    """All exact matches of nonempty keys, including competing matches."""
    where = defaultdict(list)
    for j, key in enumerate(page):
        if key is not None:
            where[key].append(j)
    return tuple(tuple(where.get(key, ())) for key in questions)


@dataclass(frozen=True)
class Marks:
    signatures: tuple

    @classmethod
    def read(cls, paper, rectangles):
        """Read a black-on-white picture. Right and bottom bounds are exclusive."""
        if paper.mode != "L":
            raise ValueError("Pass a grayscale image in paper polarity")
        ink = ImageChops.invert(paper)
        signs = []
        for box in rectangles:
            x, y, r, b = map(int, box)
            if r < x or b < y or (r - x) * (b - y) > 2**22 or max(r - x, b - y) > 65535:
                raise ValueError("Invalid sign bounds")
            signs.append(keys(ink.crop((x, y, r, b))))
        return cls(tuple(signs))

    def find(self, query, mode="trim"):
        """Match each mark in query order. Both arguments contain only pixels."""
        i = ORDER.index(mode)
        return index((v[i] for v in self.signatures), (v[i] for v in query.signatures))
