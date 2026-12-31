"""A paragraph of original glyphs that can travel as a single PNG.

The only private PNG chunk contains a width choice, a count, the digest of
the input rectangles and six unsigned integers for each cut. All non-paper
samples must come from the visible image. A missing index leaves a normal
picture. If an index is present, require the entire layout to reproduce.
"""

from __future__ import annotations

from io import BytesIO
from struct import Struct
from zlib import crc32

from PIL import Image
from radial.stream_folio import Folio, PAPER, SIDE, png
from .visual_dialogue import ink_spacing as spacing

SIGNATURE = b"\x89PNG\r\n\x1a\n"
KEY = b"eqGP"
CHUNK = Struct(">I4s")
CRC = Struct(">I")
INDEX = Struct(">BBH32s")
CUT = Struct(">6H")
MAXIMUM = 16 << 20
PIXELS = 4_194_304
CHOICES = (8, 14)
LIMIT = 4096
MARGIN = 5
LEADING = 5
GAP = 2


def arrange(run: Folio, columns=14):
    """Place unscaled marks using the physical paragraph break costs."""
    if (
        not isinstance(columns, int)
        or columns not in CHOICES
        or not isinstance(run, Folio)
        or not 1 <= len(run) <= LIMIT
        or sum(g.width * g.height for g in run.cells) > PIXELS
    ):
        raise ValueError("Use a shorter strip and a supported column count.")
    forms = [spacing.shape(cell, True) for cell in run.cells]
    layout = spacing.layout(forms, columns, GAP, paragraph=True)
    if layout is None:
        raise ValueError("Use the original grid for a wide drawing.")
    start = 0
    y = MARGIN
    width = 1
    cuts = []
    for end in layout["ends"]:
        high = max(c.height for c in run.cells[start:end])
        x = MARGIN
        for g, mark in zip(run.cells[start:end], forms[start:end], strict=True):
            t = y + (high - g.height) // 2
            right = x + mark.width
            cuts.append(
                (
                    x,
                    t,
                    right,
                    t + g.height,
                    mark.start,
                    g.width - mark.start - mark.width,
                )
            )
            x = right + GAP
        width = max(width, x - GAP + MARGIN)
        y += high + LEADING
        start = end
    height = y - LEADING + MARGIN
    if height > SIDE or width * height > PIXELS:
        raise ValueError("Use the original grid for this long answer.")
    page = Image.new("RGBA", (width, height), PAPER)
    for g, (x, t, right, bottom, left, tail) in zip(run.cells, cuts, strict=True):
        crop = g.original().crop((left, 0, g.width - tail, g.height))
        # No compositing. Preserve RGB bytes behind zero alpha too.
        page.paste(crop, (x, t, right, bottom))
    index = INDEX.pack(1, columns, len(cuts), bytes.fromhex(run.fingerprint))
    return page, index + b"".join(CUT.pack(*b) for b in cuts)


def dump(run: Folio, columns=14) -> bytes:
    page, index = arrange(run, columns)
    image = png(page)
    if image[:16] != SIGNATURE + CHUNK.pack(13, b"IHDR"):
        raise ArithmeticError("Missing PNG header.")
    chunk = CHUNK.pack(len(index), KEY) + index + CRC.pack(crc32(KEY + index))
    blob = image[:33] + chunk + image[33:]
    if len(blob) > MAXIMUM:
        raise ValueError("Supply a smaller paragraph.")
    return blob


def indexed(data: bytes) -> bool:
    """Identify our private chunk without interpreting arbitrary image metadata."""
    if not isinstance(data, bytes) or not data.startswith(SIGNATURE):
        return False
    if len(data) > MAXIMUM:
        raise ValueError("Picture exceeds 16 MiB.")
    if KEY not in data:
        return False
    pos = 8
    while pos + 8 <= len(data):
        size, key = CHUNK.unpack_from(data, pos)
        if key == KEY:
            return True
        pos += size + 12
    return False


def _geometry(data):
    if not indexed(data):
        raise ValueError("No paragraph geometry in this file.")
    # Keep the private path small. No animation, colour transforms, EXIF,
    # appended data, additional cut lists or compressed side information.
    pos = 8
    tags = []
    while pos + 12 <= len(data):
        n, tag = CHUNK.unpack_from(data, pos)
        end = pos + 8 + n
        if (
            end + 4 > len(data)
            or crc32(data[pos + 4 : end]) != CRC.unpack_from(data, end)[0]
        ):
            raise ValueError("Damaged PNG chunk.")
        if not tags:
            if (
                tag != b"IHDR"
                or n != 13
                or data[end - 5 : end] != b"\x08\x06\x00\x00\x00"
            ):
                raise ValueError("Use the original RGBA image.")
        elif len(tags) == 1:
            if tag != KEY or not INDEX.size <= n <= INDEX.size + LIMIT * CUT.size:
                raise ValueError("Missing or oversized cut list.")
            index = data[pos + 8 : end]
        elif tag == b"IEND" and n == 0 and end + 4 == len(data):
            if len(tags) > 2:
                return index
            break
        elif tag != b"IDAT" or len(tags) >= 8192:
            raise ValueError("Unexpected PNG chunks.")
        tags.append(tag)
        pos = end + 4
    raise ValueError("Incomplete paragraph PNG.")


def load(data: bytes, *, limit=LIMIT) -> Folio:
    index = _geometry(data)
    version, cols, count, digest = INDEX.unpack_from(index)
    if (
        version != 1
        or cols not in CHOICES
        or not 1 <= count <= min(limit, LIMIT)
        or len(index) != INDEX.size + count * CUT.size
    ):
        raise ValueError("Invalid paragraph dimensions.")
    cuts = tuple(CUT.iter_unpack(index[INDEX.size :]))
    if (
        sum(
            (right - x + left + tail) * (b - y)
            for x, y, right, b, left, tail in cuts
            if right > x and b > y
        )
        > PIXELS
    ):
        raise ValueError("Oversized source.")
    with Image.open(BytesIO(data), formats=("PNG",)) as page:
        if (
            page.mode != "RGBA"
            or page.width * page.height > PIXELS
            or max(page.size) > SIDE
            or page.width > cols * spacing.PITCH
        ):
            raise ValueError("Invalid sheet size.")
        run = spacing.recover(page, cuts)
        if run.fingerprint != digest.hex():
            raise ValueError("The recovered marks have changed.")
        restored, canonical = arrange(run, cols)
        if (
            restored.size != page.size
            or canonical != index
            or restored.tobytes() != page.tobytes()
        ):
            raise ValueError("The image and paragraph geometry disagree.")
        return run
