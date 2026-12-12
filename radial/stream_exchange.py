"""Portable .eqg transport for a stream of text and unencoded drawings.

The words stay uncompressed to retain the factor code's error tolerance.
Only distinct images need payloads. Names, guesses, bounding boxes and turns
are deliberately absent. Digests check content, not authorship.
"""

from struct import Struct
import zlib

from .stream_codec import LIMIT
from .stream_folio import PIXELS, Folio, Glyph, size_ok
from .stream_tape import Tape

MAGIC = b"eqglyph\x01"
HEADER = Struct("<8s32s32s32sII")
BLOCK = Struct("<HHI")
MAX_FILE = 9 * PIXELS


def dumps(tape):
    if not isinstance(tape, Tape) or tape.bank_hash != tape.bank.fingerprint:
        raise ValueError("Missing or damaged carrier")
    if sum(g.width * g.height for g in tape.bank.cells) > 2 * PIXELS or len(tape.words) > 131072 * 256:
        raise ValueError("Split large input")
    digests = [bytes.fromhex(k) for k in (tape.vocab, tape.bank_hash, tape.surface_hash)]
    if any(len(b) != 32 for b in digests):
        raise ValueError("Malformed digest")
    parts = [HEADER.pack(MAGIC, *digests, len(tape.words), len(tape.bank)), tape.words]
    for cell in tape.bank.cells:
        raw = zlib.compress(cell.rgba, level=4)
        parts.extend((BLOCK.pack(cell.width, cell.height, len(raw)), raw))
    result = b"".join(parts)
    if len(result) > MAX_FILE:
        raise ValueError("Stream exceeds file bound")
    return result


def loads(data, joint, *, pixels=2 * PIXELS):
    """Only a matching, trusted vocabulary may accept the wire format."""
    if (
        not isinstance(data, bytes)
        or not HEADER.size <= len(data) <= MAX_FILE
        or not 1 <= pixels <= 2 * PIXELS
    ):
        raise ValueError("Invalid stream length")
    magic, vocab, source, surface, size, count = HEADER.unpack_from(data)
    cursor = HEADER.size + size
    if (
        magic != MAGIC
        or vocab.hex() != joint.vocab
        or cursor > len(data)
        or size > 131072 * joint.code.stride
        or count > LIMIT
    ):
        raise ValueError("Unexpected stream header")
    words = data[HEADER.size : cursor]
    addresses = joint.code.recover(words).ids
    items = []
    remaining = pixels
    for _ in range(count):
        if cursor + BLOCK.size > len(data):
            raise ValueError("Incomplete object")
        w, h, n = BLOCK.unpack_from(data, cursor)
        cursor += BLOCK.size
        remaining -= w * h
        if not size_ok(w, h) or cursor + n > len(data) or remaining < 0 or n > 5 * w * h + 32:
            raise ValueError("Unexpected object size")
        inflater = zlib.decompressobj()
        try:
            tile = inflater.decompress(memoryview(data)[cursor : cursor + n], w * h * 4 + 1)
        except zlib.error as e:
            raise ValueError("Malformed picture") from e
        if not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
            raise ValueError("Incomplete or trailing data")
        cursor += n
        items.append(Glyph(w, h, tile))
    if cursor != len(data):
        raise ValueError("Unexpected suffix")
    # Check amplification from repeated addresses before hashing the full stream.
    total = 0
    for a in addresses:
        if a >= joint.start:
            if a - joint.start >= count:
                raise ValueError("Absent picture")
            c = items[a - joint.start]
            total += c.width * c.height
            if total > pixels:
                raise ValueError("Too many displayed pixels")
    tape = Tape(joint.vocab, Folio(tuple(items)), source.hex(), words, surface.hex())
    cells = joint.read(tape).cells
    if sum(g.width * g.height for g in cells.cells) > pixels:
        raise ValueError("Rendered sequence exceeds limit")
    return tape
