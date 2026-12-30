"""EQW1. A proposed visual stream with 32 reusable picture registers.

Keep the 128-sign row of the scan reader for each source position. The 32
formerly unused directions can retain unspelled drawings across the stream.
The encoder sees an entire message. A receiver needs only the fixed atlas,
one compressed record at a time, and at most 32 retained pictures. A caller
that collects every decoded drawing also pays for that output.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from struct import Struct
import zlib

from radial.stream_folio import Folio, Glyph, PIXELS, size_ok
from . import picture_register as schedule

MAGIC = b"eqsign\x00\x01"
HEADER = Struct("<8s32s32sI")
RECORD = Struct("<HHI")
COUNT = 8192
MAX = 5 * PIXELS
FIXED = 95
SLOT = 96
# Big-endian 1 denotes +1, as in the archived document-camera output.
ROWS = tuple(
    sum((1 - ((i & j).bit_count() & 1)) << (127 - j) for j in range(128)).to_bytes(
        16, "big"
    )
    for i in range(128)
)
ADDRESS = {row: i for i, row in enumerate(ROWS)}
VALUES = tuple(int.from_bytes(row, "big") for row in ROWS)


@lru_cache(maxsize=1)
def installed():
    from .scan_plane import atlas

    return Vocabulary(atlas())


def _ink(g):
    return g.width, g.height, g.rgba


class Vocabulary:
    def __init__(self, atlas):
        self.glyphs = tuple(Glyph(*_ink(g)) for g in atlas)
        self.lookup = {_ink(g): n for n, g in enumerate(self.glyphs)}
        if len(self.lookup) != FIXED or len(self.glyphs) != FIXED:
            raise ValueError("Expected the 95 distinct pictures in display order")
        self.key = bytes.fromhex(Folio(self.glyphs).fingerprint)


@dataclass(frozen=True)
class Packed:
    payload: bytes
    plan: schedule.Plan
    unknown: tuple[int, ...]
    peak: int
    loads: int
    distinct: int
    literal: int
    unbounded: int
    recent: int

    @property
    def signs(self):
        return signs(self.payload)


@dataclass(frozen=True)
class Restored:
    folio: Folio
    unknown: tuple[int, ...]
    errors: tuple[int, ...]
    peak: int


def _record(g):
    buf = zlib.compress(g.rgba, 4)
    return RECORD.pack(g.width, g.height, len(buf)) + buf


def _header(key, count, clean):
    # Validate structure and content after repairing the Walsh words.
    return HEADER.pack(
        MAGIC, key, sha256(key + count.to_bytes(4, "little") + clean).digest(), count
    )


def signs(payload):
    n = _shape(payload)[-1]
    return payload[HEADER.size : HEADER.size + 16 * n]


def _shape(payload):
    if not isinstance(payload, bytes) or not HEADER.size <= len(payload) <= MAX:
        raise ValueError("Invalid message size")
    head = HEADER.unpack_from(payload)
    count = head[-1]
    if (
        head[0] != MAGIC
        or count > COUNT
        or len(payload) < HEADER.size + 16 * count + (count + 7) // 8
    ):
        raise ValueError("Incomplete sign stream")
    return head


def pack(folio, *, unknown=(), book=None):
    """Encode exact visual identities. Explicitly unspelled atlas glyphs stay unspelled."""
    if (
        not isinstance(folio, Folio)
        or len(folio) > COUNT
        or sum(g.width * g.height for g in folio.cells) > PIXELS
    ):
        raise ValueError("Supply at most 8192 cells and 32 megapixels")
    book = installed() if book is None else book
    n = len(folio)
    force = set(unknown)
    if any(not schedule.integer(i) or not 0 <= i < n for i in force):
        raise ValueError("Unspelled position outside field")
    data = []
    ids = []
    who = []
    index = {}
    for i, cell in enumerate(folio.cells):
        name = _ink(cell)
        code = FIXED if i in force else book.lookup.get(name, FIXED)
        ids.append(code)
        key = None
        if code == FIXED:
            key = index.get(name)
            if key is None:
                key = len(data)
                data.append(_record(cell))
                index[name] = key
        who.append(key)
    costs = tuple(map(len, data))
    plan = schedule.fit(who, costs)
    peak = schedule.audit(who, costs, plan)
    refs = schedule.references(who, costs)
    top = HEADER.size + 16 * n + (n + 7) // 8
    # No global dynamic table goes on the wire. A slot starts on its first
    # load and can be reassigned only on the row following its final use.
    active = {}
    flags = bytearray((n + 7) // 8)
    body = []
    for j, name in enumerate(who):
        if name is None:
            continue
        if name not in active:
            body.append(data[name])
            if plan.keep[j]:
                busy = set(active.values())
                active[name] = next(r for r in range(SLOT, 128) if r not in busy)
        ids[j] = active.get(name, FIXED)
        if plan.keep[j]:
            flags[j // 8] |= 1 << (j % 8)
        else:
            active.pop(name, None)
    if active:
        raise ArithmeticError("Unterminated register")
    clean = b"".join(ROWS[i] for i in ids) + bytes(flags) + b"".join(body)
    raw = _header(book.key, n, clean) + clean
    if len(raw) != top + refs[0] - plan.saved or len(raw) > MAX:
        raise ValueError("Invalid length of picture stream")
    return Packed(
        raw,
        plan,
        tuple(i for i, k in enumerate(who) if k is not None),
        peak,
        len(body),
        len(data),
        *(v + top for v in refs),
    )


def correct(raw):
    """One exact Walsh direction within the radius, never a closest tie."""
    if not isinstance(raw, bytes) or len(raw) != 16:
        raise ValueError("One signed row required")
    idx = ADDRESS.get(raw)
    if idx is not None:
        return idx, 0
    value = int.from_bytes(raw, "big")
    for i, v in enumerate(VALUES):
        distance = (v ^ value).bit_count()
        if distance < 32:
            return i, distance
    raise ValueError("Outside the sign correction radius")


def _literal(src, left):
    h = src.read(RECORD.size)
    if len(h) != RECORD.size:
        raise ValueError("Missing drawing")
    w, t, n = RECORD.unpack(h)
    if (
        not size_ok(w, t)
        or w * t > left
        or not 1 <= n <= 4 * w * t + (4 * w * t) // 100 + 32
    ):
        raise ValueError("Invalid picture dimensions or length")
    data = src.read(n)
    if len(data) != n:
        raise ValueError("Short drawing")
    reader = zlib.decompressobj()
    try:
        pixels = reader.decompress(data, 4 * w * t + 1)
    except zlib.error as exc:
        raise ValueError("Invalid compressed drawing") from exc
    if (
        not reader.eof
        or reader.unused_data
        or reader.unconsumed_tail
        or len(pixels) != 4 * w * t
    ):
        raise ValueError("Incomplete or trailing picture data")
    return Glyph(w, t, pixels)


def receive(payload, deliver, *, book=None):
    """Deliver successive anonymous glyphs with a fixed live picture budget.

    Only commit the caller's transaction on normal return. Payload and returned
    row diagnostics are bounded by COUNT and MAX, independently of slot use.
    """
    _, key, _, n = _shape(payload)
    book = installed() if book is None else book
    if book.key != key:
        raise ValueError("Different visual repertoire")
    base = HEADER.size
    end = base + 16 * n
    cursor = end + (n + 7) // 8
    flags = payload[end:cursor]
    if n % 8 and flags[-1] >> (n % 8):
        raise ValueError("Unexpected trailing instruction")
    corrected = [correct(payload[i : i + 16]) for i in range(base, end, 16)]
    h = sha256(key + n.to_bytes(4, "little"))
    for i, _ in corrected:
        h.update(ROWS[i])
    h.update(memoryview(payload)[end:])
    if h.digest() != HEADER.unpack_from(payload)[2]:
        raise ValueError("Inconsistent picture stream")
    # Hold a cursor on the literal section. No decoded dictionary of all
    # unique pictures is allocated. At most one slot can change on a row.
    src = BytesIO(payload)
    src.seek(cursor)
    active = {}
    peak = 0
    left = PIXELS
    holes = []
    for j, (i, _) in enumerate(corrected):
        retain = flags[j // 8] >> (j % 8) & 1
        if i < SLOT and retain:
            raise ValueError("No register at this address")
        if i < FIXED:
            g = book.glyphs[i]
        else:
            holes.append(j)
            if i in active:
                g = active.pop(i)
            else:
                if i >= SLOT and not retain:
                    raise ValueError("Inactive register")
                g = _literal(src, left)
            if retain:
                active[i] = g
                peak = max(peak, len(active))
        left -= g.width * g.height
        if left < 0:
            raise ValueError("Too many delivered pixels")
        deliver(g)
    if active or src.tell() != len(payload):
        raise ValueError("Unclosed register or extra drawing")
    return tuple(holes), tuple(d for _, d in corrected), peak


def unpack(payload, *, book=None):
    """Convenience path collecting the output for a subsequent visual reader."""
    out = []
    holes, errors, peak = receive(payload, out.append, book=book)
    return Restored(Folio(tuple(out)), holes, errors, peak)
