"""Exact return channel for an author who already supplied a spelling.

The visible stream has no label hints. Only an explicitly opened .eqh package
can resolve an outline collision using choices saved by the sender. Treat the
result as user-supplied content. The digest protects integrity, not identity.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from math import prod
from struct import Struct

from .stream_codec import LIMIT
from .stream_exchange import MAX_FILE
from .stream_folio import Folio
from .stream_visible import PIN, Visible, Surface
from .stream_tape import Tape

MAGIC = b"eq-rank\x01"
HEADER = Struct("<8s32sIB")
CHECK = 32
MAX_SIDE = (3 * LIMIT + 7) // 8
MAX_DATA = HEADER.size + MAX_FILE + MAX_SIDE + CHECK


def sizes(bases):
    if len(bases) > LIMIT or any(
        (not isinstance(m, int) or isinstance(m, bool)) or not 1 <= m <= 5 for m in bases
    ):
        raise ValueError("Unknown or oversized outline group")
    choices = prod(bases)
    bits = (choices - 1).bit_length()
    return choices, bits, (bits + 7) // 8


def encode(bases, digits):
    _, _, width = sizes(bases)
    value = 0
    for n, i in zip(bases, digits, strict=True):
        if (not isinstance(i, int) or isinstance(i, bool)) or not 0 <= i < n:
            raise ValueError("Reading outside the declared group")
        value = value * n + i
    return value.to_bytes(width, "big")


def recover(bases, raw):
    groups, _, width = sizes(bases)
    if not isinstance(raw, bytes) or width != len(raw):
        raise ValueError("Noncanonical rank length")
    rank = int.from_bytes(raw, "big")
    if rank >= groups:
        raise ValueError("Unused rank or nonzero padding")
    decoded = []
    for n in reversed(bases):
        rank, digit = divmod(rank, n)
        decoded.append(digit)
    return tuple(reversed(decoded))


def bind(surface_bytes, raw, mixed):
    if (
        not isinstance(surface_bytes, bytes)
        or not 0 < len(surface_bytes) <= MAX_FILE
        or not isinstance(raw, bytes)
        or len(raw) > MAX_SIDE
        or not isinstance(mixed, bool)
    ):
        raise ValueError("Invalid outline attachment")
    payload = (
        HEADER.pack(MAGIC, bytes.fromhex(PIN), len(surface_bytes), int(mixed)) + surface_bytes + raw
    )
    return payload + sha256(payload).digest()


def separate(data):
    if not isinstance(data, bytes) or not HEADER.size + CHECK < len(data) <= MAX_DATA:
        raise ValueError("Invalid tagged frame")
    magic, pin, size, mode = HEADER.unpack_from(data)
    if (
        magic != MAGIC
        or pin.hex() != PIN
        or mode > 1
        or not 0 < size <= MAX_FILE
        or not 0 <= len(data) - HEADER.size - CHECK - size <= MAX_SIDE
    ):
        raise ValueError("Unknown frame format or length")
    if sha256(memoryview(data)[:-CHECK]).digest() != data[-CHECK:]:
        raise ValueError("Damaged tagged frame")
    cursor = HEADER.size + size
    return data[HEADER.size : cursor], data[cursor:-CHECK], bool(mode)


@dataclass(frozen=True)
class Tagged:
    displayed: Surface
    original: Folio
    lexical: Tape
    rank: bytes
    mixed: bool
    bits: int

    def archive(self):
        return bind(self.displayed.archive(), self.rank, self.mixed)

    def stats(self):
        ambiguous = self.displayed.projection.ambiguous
        return dict(
            positions=len(self.original),
            ambiguous=len(ambiguous),
            unmarked=self.displayed.reading.project(),
            typed=self.original.project(),
            header_bytes=HEADER.size,
            check_bytes=CHECK,
            choice_bits=self.bits,
            choice_bytes=len(self.rank),
            pictures_possible=self.mixed,
        )


def export(lens: Visible, value):
    """Expand printable letters. Never take a code from a glyph annotation."""
    j = lens.joint
    if isinstance(value, str):
        value = Folio.typed(value, j.alphabet.spelling.tiles)
    if not isinstance(value, Folio):
        raise TypeError("Expected text or a stream of original cells")
    old = j.encode(value)
    original = j.read(old).cells
    rendered = lens.eyes.display(j, original, pure=True, all_letters=True)
    view = lens.inspect(rendered)
    matches = view.projection.hits
    readings = [j.known(original.cells[i]) for i, _ in matches]
    # In a typed run each position is a choice among the visible readings.
    # In a mixed run a pre-existing drawing may itself coincide with an
    # indexed outline. One additional choice preserves it uninterpreted.
    mixed = any(x is None for x in readings)
    bases = tuple(len(m) + int(mixed) for _, m in matches)
    digits = tuple(
        len(m) if x is None else m.index(x) for (_, m), x in zip(matches, readings, strict=True)
    )
    return Tagged(view, original, old, encode(bases, digits), mixed, sizes(bases)[1])


def restore(lens: Visible, data: bytes):
    """Recover the sender's reading and retain exactly the same visual frame."""
    from .stream_exchange import loads

    raw, rank, mixed = separate(data)
    j = lens.joint
    tape = loads(raw, j)
    visible = lens.inspect(tape)
    matches = visible.projection.hits
    bases = tuple(len(m) + int(mixed) for _, m in matches)
    digits = recover(bases, rank)
    cells = list(visible.visual.cells)
    opaque = False
    for (i, options), x in zip(matches, digits, strict=True):
        if x == len(options):
            opaque = True
        else:
            # It must be possible to render this spelling back into
            # precisely this cell. Matching uses all four channels.
            cells[i] = j.alphabet.spelling.cell(options[x])
    if opaque != mixed:
        raise ValueError("Redundant picture mode")
    lexical = j.encode(Folio(tuple(cells)))
    original = j.read(lexical).cells
    recovered = lens.eyes.display(j, original, pure=True, all_letters=True)
    if recovered.strip_labels() != visible.visual.strip_labels():
        raise ValueError("Not a valid image of these cells")
    return Tagged(visible, original, lexical, rank, mixed, sizes(bases)[1])
