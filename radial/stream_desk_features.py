"""Local, inspectable visual activations. Imported scores never label an input for generation."""

from __future__ import annotations

from base64 import b64encode
from hashlib import sha256
import struct

from .stream_folio import Folio
from .stream_feature_carrier import Plane, MAX_PIXELS, width
from .stream_feature_bridge import Bridge

WEIGHTS = ".local/stream-v1/handwriting/character/export/reader.json"
IDENTITY = "3e9d76aff465c4a960e052949e051d0add7f684a2fc406d070f62ceb293e2ace"
MAX_EAGER = 3_000_000


def load(root):
    return Bridge.load(root / WEIGHTS, IDENTITY)


def expose(packet, capture):
    """Send the original compact field exactly once per distinct cell, within budget."""
    if packet["fingerprint"] != capture.restored.fingerprint:
        raise ValueError("Feature display is not the intercepted stream")
    held = capture.receipt()
    left = MAX_EAGER
    blobs = {}
    for k, wire in enumerate(capture.packets):
        if len(wire) <= left:
            left -= len(wire)
            blobs[str(k)] = b64encode(wire).decode("ascii")
    held.update(slots=capture.positions, wires=blobs, attached=len(blobs))
    packet["features"] = held
    return packet


def at(bridge, cell):
    if bridge is None or cell.width * cell.height > MAX_PIXELS:
        return None
    return bridge.convey(Folio((cell,))).at(0)


def observation(bridge, data, *, digest=None, intervention=False, value=None):
    """Return an original and a separable hypothesis. Only an explicit edit changes the latter."""
    original = Plane.from_bytes(data)
    if digest is not None and digest != original.glyph.digest:
        raise ValueError("Feature packet and visible glyph differ")
    view = None
    name = None
    reason = None
    if bridge is None:
        if intervention:
            raise ValueError("A reading edit needs the matching visual reader")
        reason = "no_reader"
    else:
        try:
            record, view = bridge.inspect(data, change=intervention, value=value)
        except (ArithmeticError, ValueError):
            if intervention:
                raise
            # A valid, foreign binary activation still carries displayable RGBA.
            reason = "incompatible"
        else:
            data = record.to_bytes()
            if record.glyph.digest != original.glyph.digest:
                raise ArithmeticError("An intervention changed the drawing")
            original = record
            name = view.reading.text
    glyph = original.glyph
    return Folio((glyph,)), dict(
        eqv=b64encode(data).decode("ascii"),
        checksum=sha256(data).hexdigest(),
        model=original.model.hex(),
        bytes=len(data),
        width=width(len(data)),
        digest=glyph.digest,
        blank=original.blank,
        edited=original.changed is not None,
        available=view is not None,
        reason=reason,
        # These coordinates are for inspection. The classifier has no privileged title.
        vector=list(struct.unpack("<128f", original.features[:512])),
        hypothesis=name,
        decision=view.reading.summary() if view is not None else None,
    )
