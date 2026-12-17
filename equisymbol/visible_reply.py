"""Portable visible answers with a reversible path through EquiSymbol.

Spelling is a display computed from the returned rectangles. Opaque images
survive in a local bank. Its codes are never fed into an ordinary embedding.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from radial import stream_exchange as exchange
from radial.stream_folio import Folio, png
from radial.ilm.tokens import Pieces

from . import visual_workspace as room


@dataclass(frozen=True)
class Carrier:
    """One complete visible sequence, including drawings without a name."""

    ink: Folio
    payload: bytes
    addresses: tuple[int, ...]
    unidentified: tuple[tuple[int, int], ...]
    characters: tuple[str | None, ...]
    corrections: int

    @classmethod
    def receive(cls, joint, payload, *, pixels=32_000_000):
        if len(payload) > room.MAX_INPUT:
            raise ValueError("Use a shorter glyph packet")
        mixed = exchange.loads(payload, joint, pixels=pixels)
        stream = joint.read(mixed)
        if len(stream.cells) > room.MAX_SIGNS:
            raise ValueError("Supply no more than 8192 marks")
        chars = tuple(joint.known(c) for c in stream.cells.cells)
        if tuple(i for i, v in enumerate(chars) if v is None) != tuple(i for i, _ in stream.objects):
            raise ValueError("The unlabelled positions do not agree")
        changed = sum(int(a) + int(b) for a, b in stream.errors)
        if not stream.objects and chars:
            text = (
                Pieces.native(list(stream.addresses)).text
                if len(chars) <= 4096
                else b"".join(joint.alphabet.words[i] for i in stream.addresses).decode("utf8")
            )
            if text != "".join(chars):
                raise ValueError("Token restoration differs from pictured spelling")
        return cls(
            stream.cells.strip_labels(), payload, stream.addresses, stream.objects, chars, changed
        )

    @classmethod
    def make(cls, joint, ink):
        if not isinstance(ink, Folio):
            raise TypeError("Supply an ordered strip of visible marks")
        original = ink.strip_labels()
        if (
            len(original) > room.MAX_SIGNS
            or sum(c.width * c.height for c in original.cells) > 32_000_000
        ):
            raise ValueError("Supply a shorter glyph stream")
        # Reconstruct solely from public bytes before offering any download.
        result = cls.receive(joint, exchange.dumps(joint.encode(original)))
        if result.ink != original:
            raise ValueError("The mixed channel changed the returned ink")
        return result

    def report(self, pool):
        order = []
        for mark, name in zip(self.ink.cells, self.characters, strict=True):
            key = mark.digest
            if key not in pool:
                data = png(mark.original())
                pool[key] = dict(text=name, width=mark.width, height=mark.height, png=room.encoded(data))
            order.append(key)
        return dict(
            order=order,
            count=len(order),
            fingerprint=self.ink.fingerprint,
            text=None if self.unidentified else "".join(self.characters),
            unlabelled=self.unidentified,
            distinct_shapes=len({k for _, k in self.unidentified}),
            symbols=self.addresses,
            corrected=self.corrections,
            packet=room.encoded(self.payload),
            packet_bytes=len(self.payload),
            sha256=sha256(self.payload).hexdigest(),
        )


class Display:
    """Share only identical physical bitmaps within a single response."""

    def __init__(self, joint):
        self.joint = joint
        self.pool = {}
        self.streams: dict[str, dict[str, Any]] = {}

    def add(self, label, ink):
        if label in self.streams:
            raise ValueError("Each output needs its own label")
        result = Carrier.make(self.joint, ink)
        self.streams[label] = result.report(self.pool)

    def seal(self, **data):
        encoded = sum(len(s["packet"]) for s in self.streams.values()) + sum(
            len(d["png"]) for d in self.pool.values()
        )
        if encoded > room.MAX_FILES:
            raise ValueError("The visual export is too large. Use a shorter page.")
        return dict(
            **data,
            streams=self.streams,
            shapes=self.pool,
            channel={
                "vocab": self.joint.vocab,
                "tokens": self.joint.static,
                "bank_base": self.joint.start,
                "factor_width": self.joint.code.side,
                "bytes_per_address": self.joint.code.stride,
            },
        )


def material(joint, value):
    if isinstance(value, dict) and set(value) == {"packet"}:
        return Carrier.receive(joint, room.received(value["packet"])).ink
    return room.part(value)
