"""A page made of EQG marks. The white support carries no raster.

A proposal can be a full word, overlapping drawing or individual mark. The
remainder is a set of *fragments*, with no claim to semantic segmentation.
Coordinates are integral, half open, measured in oriented RGB pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

from PIL import Image, ImageChops

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from . import ink, layout

VIEWS = ("complete", "words", "remainder", "strip")
TILE = 32
CHARGE = 16
# A 16-bit position plus dimensions from the mark. One line and score for
# proposals only. The header and chunk table have no text or image fields.
HEAD = Struct("<8sHHIIH32s")
PLACE = Struct("<HHId")
ORIGIN = Struct("<HH")
BLOCK = Struct("<H32s")
MAGIC = b"EQGpage1"
MAX_MARKS = 524288
MAX_BLOCKS = 192
MAX_CHUNK = 24 << 20
MAX_INDEX = 3 << 20
MAX_PACKET = 336 << 20


def charge(rect):
    x, y, r, b = rect
    return CHARGE + 4 * (r - x) * (b - y)


def _plan(mask, x, y):
    bounds = mask.getbbox()
    if bounds is None:
        return 0, ()
    a, t, r, b = bounds
    box = (a + x, t + y, r + x, b + y)
    best = charge(box)
    w, h = mask.size
    if max(w, h) > 4:
        # A strict improvement needs >=2 nonempty boxes (one box has
        # the same tight envelope), hence >=5 removable white pixels.
        # A fully painted mask is the common case on a photograph.
        if best > 2 * CHARGE + 4 * mask.histogram()[255]:
            if w >= h:
                dx, dy = w // 2, 0
                end = dx, h
            else:
                dx, dy = 0, h // 2
                end = w, dy
            u, p = _plan(mask.crop((0, 0, *end)), x, y)
            v, q = _plan(mask.crop((dx, dy, w, h)), x + dx, y + dy)
            if u + v < best:
                return u + v, p + q
    return best, (box,)


def boxes(image):
    """Charge and location of a minimum-cost set of boxes on the binary tree."""
    layout.checked_image(image)
    # Each nonwhite pixel counts, even a single unit of change in blue.
    red, green, blue = image.split()
    mask = ImageChops.darker(red, ImageChops.darker(green, blue)).point(
        [255] * 255 + [0]
    )
    used = base = 0
    out = []
    for y in range(0, image.height, TILE):
        for x in range(0, image.width, TILE):
            crop = mask.crop(
                (x, y, min(x + TILE, image.width), min(y + TILE, image.height))
            )
            root = crop.getbbox()
            if root is None:
                continue
            base += charge(root)
            cost, parts = _plan(crop, x, y)
            used += cost
            out.extend(parts)
            if len(out) > MAX_MARKS:
                raise ValueError("Tile this page in smaller regions")
    return tuple(out), used, base


def chunk_name(i):
    return f"marks-{i:03}.eqg"


def _chunks(cells):
    # The usual address-order deduplication stays local to each packet.
    batch = []
    size = 0
    for g in cells:
        q = g.width * g.height
        if batch and (len(batch) == 8192 or size + q > 4_000_000):
            yield Folio(tuple(batch))
            batch = []
            size = 0
        batch.append(g)
        size += q
    if batch:
        yield Folio(tuple(batch))


@dataclass(frozen=True)
class Stream:
    size: tuple[int, int]
    places: tuple[layout.Place, ...]
    fragments: tuple[tuple[int, int], ...]
    marks: tuple[Glyph, ...]

    @classmethod
    def extract(cls, page):
        rest = page.render("paper")
        loc, _, _ = boxes(rest)
        fill = tuple(Glyph.from_image(rest.crop(b)) for b in loc)
        return cls(
            page.size,
            page.places,
            tuple(b[:2] for b in loc),
            page.words.strip_labels().cells + fill,
        )

    @property
    def count(self):
        return len(self.places)

    def layers(self):
        """Construct both layers from nothing but positions and authenticated ink."""
        if len(self.marks) != self.count + len(self.fragments):
            raise ValueError("The mark count does not match its geometry")
        img = Image.new("RGB", self.size, ink.WHITE)
        for (x, y), g in zip(self.fragments, self.marks[self.count :], strict=True):
            if not (
                0 <= x <= img.width - g.width
                and 0 <= y <= img.height - g.height
                and max(g.width, g.height) <= TILE
            ):
                raise ValueError("Fragment outside support")
            img.paste(g.original().convert("RGB"), (x, y))
        return layout.Page(
            Glyph.from_image(img), Folio(self.marks[: self.count]), self.places
        )

    def render(self, view="complete", *, changes=None):
        if view not in VIEWS:
            raise ValueError("Unknown reading view")
        page = self.layers()
        if view == "strip":
            if changes:
                raise ValueError("Reflow the original word sequence")
            if not self.count:
                return Image.new("RGB", self.size, ink.WHITE)
            return ink.compose(page.words)
        return page.render("paper" if view == "remainder" else view, changes=changes)

    def pack(self):
        records = {}
        parts = []
        for i, b in enumerate(_chunks(self.marks)):
            if i >= MAX_BLOCKS:
                raise ValueError("Too many packets for one page")
            data = Carrier.make(lexicon(), b).payload
            records[chunk_name(i)] = data
            parts.append(BLOCK.pack(len(b), sha256(data).digest()))
        body = b"".join(PLACE.pack(*p.box[:2], p.line, p.score) for p in self.places)
        body += b"".join(ORIGIN.pack(*o) for o in self.fragments)
        header = HEAD.pack(
            MAGIC,
            *self.size,
            self.count,
            len(self.fragments),
            len(parts),
            bytes.fromhex(ink.visual_hash(self.render())),
        )
        index = header + b"".join(parts) + body
        records["page.bin"] = index + sha256(index).digest()
        return records

    @classmethod
    def unpack(cls, records):
        meta, entries, positions = parse(records.get("page.bin", b""))
        w, h, n, k, key = meta
        if set(records) != {"page.bin", *(chunk_name(i) for i in range(len(entries)))}:
            raise ValueError("Unexpected or missing mark packet")
        marks = []
        size = pixels = 0
        for i, (count, check) in enumerate(entries):
            payload = records[chunk_name(i)]
            size += len(payload)
            if (
                size > MAX_PACKET
                or len(payload) > MAX_CHUNK
                or sha256(payload).digest() != check
            ):
                raise ValueError("Wrong mark packet")
            wire = Carrier.receive(
                lexicon(),
                payload,
                pixels=min(ink.MAX_PIXELS, 2 * ink.MAX_PIXELS - pixels),
            )
            if wire.corrections or len(wire.ink) != count:
                raise ValueError("Noncanonical mark stream")
            for g in wire.ink.cells:
                if g.rgba[3::4] != b"\xff" * (g.width * g.height):
                    raise ValueError("Expected white-backed marks")
                pixels += g.width * g.height
                marks.append(g)
        places = []
        for i in range(n):
            x, y, line, score = PLACE.unpack_from(positions, i * PLACE.size)
            g = marks[i]
            if line >= layout.LIMIT:
                raise ValueError("Invalid line")
            place = layout.Place((x, y, x + g.width, y + g.height), line, score)
            place.check((w, h))
            places.append(place)
        loc = tuple(ORIGIN.iter_unpack(positions[PLACE.size * n :]))
        stream = cls((w, h), tuple(places), loc, tuple(marks))
        img = stream.render()
        if bytes.fromhex(ink.visual_hash(img)) != key:
            raise ValueError("Marks do not recover the expected page")
        # Every proposed crop agrees even on overlaps. Reject inconsistent
        # hidden fragments and redundant ink inside the proposed regions.
        clean = layout.Page.take(img, places)
        if clean.words.cells != stream.marks[:n] or cls.extract(clean) != stream:
            raise ValueError("Inconsistent or noncanonical fragment geometry")
        return stream


def parse(data):
    if (
        not HEAD.size + 32 <= len(data) <= MAX_INDEX
        or sha256(data[:-32]).digest() != data[-32:]
    ):
        raise ValueError("Missing or invalid mark index")
    magic, w, h, n, k, total, key = HEAD.unpack_from(data)
    if not (
        magic == MAGIC
        and 1 <= min(w, h)
        and max(w, h) <= 16384
        and w * h <= ink.MAX_PIXELS
        and n <= layout.LIMIT
        and k <= MAX_MARKS
        and total <= MAX_BLOCKS
        and len(data)
        == HEAD.size + total * BLOCK.size + PLACE.size * n + ORIGIN.size * k + 32
    ):
        raise ValueError("Invalid page geometry")
    offset = HEAD.size + total * BLOCK.size
    entries = tuple(BLOCK.iter_unpack(data[HEAD.size : offset]))
    if sum(x for x, _ in entries) != n + k or any(
        not 1 <= x <= 8192 for x, _ in entries
    ):
        raise ValueError("Inconsistent packet counts")
    return (w, h, n, k, key), entries, data[offset:-32]
