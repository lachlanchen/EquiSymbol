"""Two aligned glyph streams. Read a working image, quote from the original."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json

from radial.ilm.language import Tape
from radial.ilm.paper import BookInput
from radial.ilm.quotation import quote
from radial.ilm.tokens import ROOT, TILES
from .relations import Alignment, Gate, alphabet

__all__ = ["Exposure", "OpticalInput", "press", "UNTIED"]

UNTIED = Gate(-float("inf"), 0)


def press():
    """The full trained type case in its recorded order. Omit even the text sidecar."""
    raw = (ROOT / "models/glyph-stream/tiles/manifest.json").read_bytes()
    if sha256(raw).hexdigest() != TILES:
        raise ValueError("Print manifest changed")
    chars = json.loads(raw)["alphabet"]
    layer = BookInput(press="trained")
    tape = layer.stream(*(chars[i : i + 8192] for i in range(0, len(chars), 8192))).blind()
    if len(tape) != len(chars):
        raise ArithmeticError("Expected a cell per type")
    return tape


@dataclass(frozen=True)
class Exposure:
    """Inspect, route or intervene at the point between cutting and reading.

    The canonical view may be mistaken even at high confidence. The address of
    a title on that view is also an address on the unmodified camera stream.
    """

    alignment: Alignment
    gate: Gate = UNTIED

    def __post_init__(self):
        if not isinstance(self.alignment, Alignment) or not isinstance(self.gate, Gate):
            raise TypeError("Supply an aligned stream and a visual gate")

    @property
    def original(self):
        return self.alignment.query

    @cached_property
    def working(self):
        tape = self.alignment.visual(self.gate)
        if len(tape) != len(self.original):
            raise ArithmeticError("Positions changed")
        return tape

    def restore(self, reference):
        """Quote the selected ink and its input boxes. Reject a span from another question."""
        if reference.question not in (self.working.visual, self.original.visual):
            raise ValueError("The source of the address has changed")
        span = reference.address
        return quote(self.original, span.left, span.right)

    def visit(self, reader, *, original=False):
        """Do one learned selection and one page lookup. No retry by dictionary membership."""
        if not isinstance(original, bool):
            raise TypeError("Use a boolean view flag")
        return reader.visit(self.original if original else self.working)


class OpticalInput:
    """Fit no new weights. Attach an open, replaceable visual alphabet to a camera.

    A custom reference can be any Tape, including previously unseen handwritten
    forms without text labels. A blank, tie or refusal leaves the crop in place.
    For typed input, tokens or exact glyph packets use layer.stream directly.
    """

    def __init__(
        self,
        reference=None,
        *variants,
        device="cpu",
        checkpoint=None,
        gate=UNTIED,
        layer=None,
        fold=False,
        batch=256,
    ):
        if not isinstance(gate, Gate):
            raise TypeError("Expected a visual gate")
        self.layer = BookInput(press="trained") if layer is None else layer
        self.gate = gate
        self.index = alphabet(
            press() if reference is None else reference,
            *variants,
            device=device,
            checkpoint=checkpoint,
            fold=fold,
            batch=batch,
        )

    def read(self, source, *, gate=None):
        """Accept a whole page, a measured Tape, or any input of the selected layer."""
        tape = source if isinstance(source, Tape) else self.layer.stream(source)
        return Exposure(self.index.align(tape), self.gate if gate is None else gate)
