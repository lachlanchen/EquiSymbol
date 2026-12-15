"""An idempotent map on exact ink. Apply it inside the reader, never to the source."""

from __future__ import annotations

import gzip
from hashlib import sha256
from struct import Struct
from dataclasses import dataclass
from . import form_ink as ink

SIZE = 1024
_HEAD = Struct("<8s32sII")
_MAGIC = b"INKPAIR1"
_INDEX = Struct("<I")


def _exact(t):
    if not isinstance(t, bytes) or len(t) != SIZE:
        raise ValueError("Expected exactly one 32 by 32 grey cell")
    return t


def _primary(values):
    keys = sorted(set(map(_exact, values)))
    if not keys:
        raise ValueError("Empty ink alphabet")
    h = sha256()
    for key in keys:
        h.update(key)
    return keys, h.digest()


@dataclass(frozen=True, slots=True)
class Faces:
    """A nonprimary source may have at most one primary representative."""

    _edits: dict[bytes, bytes]

    @classmethod
    def compile(cls, first, second):
        rows = list(first)
        keys, seal = _primary(rows)
        by_key = {x: i for i, x in enumerate(keys)}
        target = {}
        missing = same = 0
        for p, s in zip(rows, second, strict=True):
            if s is None:
                missing += 1
                continue
            _exact(s)
            if s == p:
                same += 1
            target.setdefault(s, set()).add(p)
        protected = ambiguous = 0
        edges = bytearray()
        for s, dest in sorted(target.items()):
            if s in by_key:
                protected += int(dest != {s})
                continue
            if len(dest) != 1:
                ambiguous += 1
                continue
            p = next(iter(dest))
            if not any(s) or not any(p):
                raise ValueError("May not change whitespace")
            edges.extend(s)
            edges.extend(_INDEX.pack(by_key[p]))
        n = len(edges) // (SIZE + 4)
        tab = _HEAD.pack(_MAGIC, seal, len(keys), n) + edges
        blob = gzip.compress(tab, compresslevel=6, mtime=0)
        result = dict(
            scalars=len(rows),
            primary=len(keys),
            secondary=len(target),
            missing=missing,
            coincident=same,
            blank_primary=sum(not any(k) for k in rows),
            blank_secondary=int(bytes(SIZE) in target),
            ambiguous=ambiguous,
            protected=protected,
            changes=n,
            primary_sha256=seal.hex(),
            raw=len(tab),
            packed=len(blob),
            sha256=sha256(blob).hexdigest(),
        )
        instance = cls.read(first=keys, data=blob, pin=result["sha256"])
        for k in keys:
            assert instance(k) == k
        for s, dest in target.items():
            expected = s if len(dest) != 1 or s in by_key else next(iter(dest))
            assert instance(s) == expected and instance(expected) == expected
        return blob, result

    @classmethod
    def read(cls, first, data, pin):
        if not pin or sha256(data).hexdigest() != pin:
            raise ValueError("Different print relation")
        keys, seal = _primary(first)
        table = gzip.decompress(data)
        if len(table) < _HEAD.size:
            raise ValueError("Truncated header")
        magic, expected, n, count = _HEAD.unpack_from(table)
        if (magic, expected, n) != (_MAGIC, seal, len(keys)) or len(table) != _HEAD.size + count * (
            SIZE + 4
        ):
            raise ValueError("Wrong alphabet or incomplete table")
        protected = frozenset(keys)
        edits = {}
        last = b""
        for off in range(_HEAD.size, len(table), SIZE + 4):
            source = table[off : off + SIZE]
            (index,) = _INDEX.unpack_from(table, off + SIZE)
            if (
                source <= last
                or index >= n
                or source in protected
                or not any(source)
                or not any(keys[index])
            ):
                raise ValueError("Invalid ink relation")
            last = source
            edits[source] = keys[index]
        return cls(edits)

    def __call__(self, cell: bytes):
        return self._edits.get(_exact(cell), cell)

    def map(self, cells):
        return tuple(self(x) for x in cells)

    def glyph(self, mark):
        """Do not grant a match on downsampling, luminance or an invisible channel."""
        if (mark.width, mark.height) != (32, 32):
            return None
        data = mark.rgba
        gray = data[0::4]
        if gray != data[1::4] or gray != data[2::4] or data[3::4] != b"\xff" * SIZE:
            return None
        return self(gray.translate(_NEGATIVE))

    def observe(self, source):
        # Only the projection enters dense scores. Lookup always checks the full original.
        return tuple(x if (x := self.glyph(g)) is not None else ink.visible(g) for g in source.cells)

    def find(self, directory, mark):
        p = self.glyph(mark)
        return directory.find(p) if p is not None else None


_NEGATIVE = bytes(reversed(range(256)))
