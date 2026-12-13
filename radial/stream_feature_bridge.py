"""Intercept pictures inside a mixed request, before either answer path runs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from time import perf_counter

from .stream_feature_carrier import FeatureCamera, Plane, MAX_PIXELS
from .stream_folio import Folio

# Per request. Additional positions retain their original reversible
# EquiSymbol tape. They are never dropped or substituted with a guess.
EXPOSE = 1024
BATCH = 32


@dataclass(frozen=True)
class Intercept:
    restored: Folio
    positions: tuple[int, ...]
    packets: tuple[bytes, ...]
    seconds: float

    def receipt(self):
        return dict(
            source=self.restored.fingerprint,
            positions=len(self.positions),
            processed=sum(x >= 0 for x in self.positions),
            features=len(self.packets),
            bytes=sum(len(w) for w in self.packets),
            seconds=self.seconds,
            sha256=sha256(b"".join(sha256(w).digest() for w in self.packets)).hexdigest(),
        )

    def at(self, i):
        j = self.positions[i]
        return None if j < 0 else self.packets[j]


class Bridge:
    """No OCR class or lookup string is required for the visible channel."""

    def __init__(self, camera: FeatureCamera):
        self.camera = camera

    @classmethod
    def load(cls, path, pin):
        return cls(FeatureCamera.load(path, pin))

    def convey(self, source: Folio):
        start = perf_counter()
        if not isinstance(source, Folio):
            raise ValueError("Pass the captured glyph stream")
        idx = {}
        pending = []
        positions = []
        for c in source.cells:
            k = (c.width, c.height, c.rgba)
            if k not in idx and len(pending) < EXPOSE and c.width * c.height <= MAX_PIXELS:
                idx[k] = len(pending)
                pending.append(c)
            positions.append(idx.get(k, -1))
        wires = []
        recovered = []
        lft = 0
        while lft < len(pending):
            n = 0
            end = lft
            while end < min(lft + BATCH, len(pending)):
                size = pending[end].width * pending[end].height
                if n + size > 8 * MAX_PIXELS:
                    break
                n += size
                end += 1
            images = [c.original() for c in pending[lft:end]]
            for p in self.camera.planes(images):
                # The downstream surface comes from the inverse activation.
                decoded = Plane.from_field(p.field)
                wires.append(decoded.to_bytes())
                recovered.append(decoded.glyph)
            lft = end
        result = []
        for meta, k in zip(source.cells, positions, strict=True):
            if k < 0:
                result.append(meta)
                continue
            s = recovered[k]
            if (s.width, s.height, s.rgba) != (meta.width, meta.height, meta.rgba):
                raise ArithmeticError("Lossy glyph intervention")
            # Preserve source geometry and hypotheses only after readback.
            result.append(replace(meta, rgba=s.rgba))
        return Intercept(Folio(tuple(result)), tuple(positions), tuple(wires), perf_counter() - start)

    def request(self, q):
        a = self.convey(q.seen.folio)
        b = self.convey(q.question.folio) if q.question is not None else None
        seen = replace(q.seen, folio=a.restored)
        asked = replace(q.question, folio=b.restored) if b is not None else None
        seen.verify()
        if asked is not None:
            asked.verify()
        return replace(q, seen=seen, question=asked), a, b

    def raw(self, wire):
        """Use a supplied body even when its original recognizer is absent."""
        return Folio((Plane.from_bytes(wire).glyph,))

    def inspect(self, wire, *, change=False, value=None):
        incoming = Plane.from_bytes(wire)
        if change:
            incoming = Plane.from_field(self.camera.intervene(incoming.field, value))
        decision = self.camera.expand(incoming)
        return incoming, decision
