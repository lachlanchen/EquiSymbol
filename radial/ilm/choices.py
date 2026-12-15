"""An optional, reversible choice record for a stream with coincident images.

The folio remains independent. The record stores only which positions have
a choice and the rank of each selected key within its exact image class.
No nearest-neighbour resolution, inferred names or history enter the codec.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import blake2s, sha256
from math import prod
from struct import Struct
from types import MappingProxyType

from ..stream_folio import Glyph, Folio

HEADER = Struct("<4sBI32s32s")
MAGIC = b"EQC1"
CHECK = 16
ALL, NONE, SOME = range(3)


def _product_code(xs):
    """Little-endian digits. Balanced multiplication avoids a long serial dependency."""
    layer = list(xs)
    if not layer:
        return 0, 1
    while len(layer) > 1:
        nxt = []
        for i in range(0, len(layer) - 1, 2):
            a, m = layer[i]
            b, n = layer[i + 1]
            nxt.append((a + b * m, m * n))
        if len(layer) & 1:
            nxt.append(layer[-1])
        layer = nxt
    return layer[0]


def _digits(n, bases):
    if len(bases) < 2:
        if bases:
            yield n
        return
    middle = len(bases) // 2
    right, left = divmod(n, prod(bases[:middle]))
    yield from _digits(left, bases[:middle])
    yield from _digits(right, bases[middle:])


def _check(raw):
    # An error detector, not an assertion of authorship.
    return blake2s(raw, digest_size=CHECK).digest()


@dataclass(frozen=True, slots=True)
class Size:
    cells: int
    selected: int
    ambiguous: int
    choice_bits: int
    occupancy_bytes: int
    total_bytes: int


def _style(n, assigned):
    return ALL if n == assigned else NONE if not assigned else SOME


@dataclass(frozen=True, slots=True, init=False, repr=False, eq=False)
class GlyphBank:
    """Ordered (bytes, Glyph) entries. Exact image classes ignore reading metadata.

    Byte names must be distinct. A name may be an opaque user identifier,
    a byte fragment, or a UTF-8 scalar. An unselected input has no asserted
    identity, even if a bank picture matches it.
    """

    names: tuple
    digest: bytes
    _by_picture: object
    _places: tuple

    def __init__(self, entries):
        h = sha256(b"ordered-glyph-bank/1")
        names = []
        groups = defaultdict(list)
        places = []
        for k, (name, g) in enumerate(entries):
            if (
                k >= 1 << 20
                or not isinstance(name, bytes)
                or not 0 < len(name) <= 65536
                or not isinstance(g, Glyph)
            ):
                raise ValueError("Use up to a million distinct byte names with original pictures")
            names.append(name)
            image = bytes.fromhex(g.digest)
            h.update(len(name).to_bytes(4, "little") + name + image)
            members = groups[image]
            places.append((image, len(members)))
            members.append(k)
        if not names or len(names) != len(set(names)):
            raise ValueError("Empty or duplicated identity")
        object.__setattr__(self, "names", tuple(names))
        object.__setattr__(self, "digest", h.digest())
        object.__setattr__(
            self, "_by_picture", MappingProxyType({k: tuple(v) for k, v in groups.items()})
        )
        object.__setattr__(self, "_places", tuple(places))

    def matches(self, glyph):
        if not isinstance(glyph, Glyph):
            raise TypeError("Original picture required")
        return self._by_picture.get(bytes.fromhex(glyph.digest), ())

    def _encode(self, visual, choices):
        if not isinstance(visual, Folio):
            raise TypeError("Use a Folio")
        occupancy = bytearray((len(visual) + 7) // 8)
        active = 0
        digits = []
        for i, (g, k) in enumerate(zip(visual.cells, choices, strict=True)):
            if k is None:
                continue
            if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < len(self.names):
                raise ValueError("Invalid choice")
            h, digit = self._places[k]
            if h != bytes.fromhex(g.digest):
                raise ValueError("Choice does not represent these pixels")
            base = len(self._by_picture[h])
            if base > 1:
                digits.append((digit, base))
            occupancy[i >> 3] |= 1 << (i & 7)
            active += 1
        code, count = _product_code(digits)
        bits = (count - 1).bit_length()
        kind = _style(len(visual), active)
        mask = bytes(occupancy) if kind == SOME else b""
        raw = (
            HEADER.pack(MAGIC, kind, len(visual), self.digest, bytes.fromhex(visual.fingerprint))
            + mask
            + code.to_bytes((bits + 7) // 8, "little")
        )
        return raw + _check(raw), Size(
            len(visual), active, len(digits), bits, len(mask), len(raw) + CHECK
        )

    def pack(self, visual, choices):
        """Use bank indices for known marks and None for untouched input cells."""
        return self._encode(visual, choices)[0]

    def size(self, visual, choices):
        return self._encode(visual, choices)[1]

    def unpack(self, visual, packet):
        """Return bank indices, leaving all unasserted positions at None."""
        if not isinstance(visual, Folio):
            raise TypeError("Use a Folio")
        n = len(visual)
        limit = (
            HEADER.size + CHECK + ((n + 7) // 8) + ((n * (len(self.names) - 1).bit_length() + 7) // 8)
        )
        if not isinstance(packet, bytes) or not HEADER.size + CHECK <= len(packet) <= limit:
            raise ValueError("Invalid packet length")
        payload = packet[:-CHECK]
        if _check(payload) != packet[-CHECK:]:
            raise ValueError("Corrupt packet")
        magic, kind, length, bank, pixels = HEADER.unpack_from(payload)
        if (magic, length, bank, pixels) != (MAGIC, n, self.digest, bytes.fromhex(visual.fingerprint)):
            raise ValueError("Stream or bank mismatch")
        offset = HEADER.size
        if kind == ALL:
            active = range(n)
        elif kind == NONE and n:
            active = ()
        elif kind == SOME:
            end = offset + (n + 7) // 8
            if end > len(payload):
                raise ValueError("Incomplete occupancy")
            mask = payload[offset:end]
            if n % 8 and mask[-1] >> (n % 8):
                raise ValueError("Noncanonical occupancy padding")
            active = [i for i in range(n) if mask[i >> 3] & (1 << (i & 7))]
            if _style(n, len(active)) != SOME:
                raise ValueError("Noncanonical occupancy")
            offset = end
        else:
            raise ValueError("Invalid occupancy")
        result = [None] * n
        pending = []
        for i in active:
            choices = self.matches(visual.cells[i])
            if not choices:
                raise ValueError("No bank match")
            if len(choices) == 1:
                result[i] = choices[0]
            else:
                pending.append((i, choices))
        radices = [len(g) for _, g in pending]
        count = prod(radices)
        code = int.from_bytes(payload[offset:], "little")
        if len(payload) != offset + ((count - 1).bit_length() + 7) // 8 or code >= count:
            raise ValueError("Noncanonical choice rank")
        for (i, v), j in zip(pending, _digits(code, radices), strict=True):
            result[i] = v[j]
        return tuple(result)

    def resolve(self, visual, packet):
        return tuple(None if j is None else self.names[j] for j in self.unpack(visual, packet))

    def splice(self, visual, packet, start, stop, replacement, choices=None):
        """Copy unmodified regions. Replacement cells default to unnamed, even on a pixel tie."""
        old = self.unpack(visual, packet)
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(stop, int)
            or isinstance(stop, bool)
            or not 0 <= start <= stop <= len(visual)
            or not isinstance(replacement, Folio)
        ):
            raise ValueError("Use a valid interval and a replacement Folio")
        known = (None,) * len(replacement) if choices is None else tuple(choices)
        if len(known) != len(replacement):
            raise ValueError("Replacement size mismatch")
        result = Folio(visual.cells[:start] + replacement.cells + visual.cells[stop:]).strip_labels()
        return result, self.pack(result, old[:start] + known + old[stop:])
