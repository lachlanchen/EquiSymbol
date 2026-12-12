"""Input and reply adapters for native, assisted and interleaved reading.

The optical representation and its optional unambiguous spelling are two
views. Only the original view is authoritative for display and export.
"""

from dataclasses import dataclass
from pathlib import Path
from .stream_exchange import MAGIC, dumps, loads
from .stream_folio import Folio
from .stream_outlines import Impressions, Projection
from .stream_tape import Joint, Tape

INDEX = Path(__file__).resolve().parents[1] / "models/glyph-stream/impressions/manifest.json"
PIN = "37da2b5044fe6bf662cdda0a36aa85cb1baee2d996fc0af7f2dd47d8595a333b"


@dataclass(frozen=True)
class Surface:
    projection: Projection
    tape: Tape
    lexical: Tape

    @property
    def visual(self):
        return self.projection.original

    @property
    def reading(self):
        return self.projection.reading

    def archive(self):
        return dumps(self.tape)

    def framed(self, columns=16):
        return self.visual.framed(columns=columns)


@dataclass(frozen=True)
class Answer:
    question: Surface | None
    request: Surface | None
    generated: object
    answer: Surface


class Visible:
    def __init__(self, joint: Joint, eyes: Impressions):
        self.joint = joint
        self.eyes = eyes

    @classmethod
    def load(cls, joint, *, file=INDEX, expected=PIN, **kw):
        return cls(joint, Impressions.load(file, expected, **kw))

    def inspect(self, value, *, pure=False, all_letters=False):
        """Read text, a lossless image frame, a mixed tape or an existing Folio.

        An imported image or mixed file always retains its exact original
        pixels. Pure mode affects new renderings only.
        """
        if isinstance(value, str):
            f = self.eyes.typed(self.joint, value, pure=pure, all_letters=all_letters)
        elif isinstance(value, bytes):
            if value.startswith(MAGIC):
                return self.inspect(loads(value, self.joint))
            f = Folio.read(value)
        elif isinstance(value, Folio):
            f = value
        elif isinstance(value, Tape):
            f = self.joint.read(value).cells
        else:
            raise TypeError("Expected text, an image frame or a glyph stream")
        tape = self.joint.encode(f)
        recovered = self.joint.read(tape).cells
        p = self.eyes.project(self.joint, recovered)
        lexical = self.joint.encode(p.reading) if p.hits else tape
        return Surface(p, tape, lexical)

    def display(self, reply, *, pure=False, all_letters=False):
        cells = self.eyes.display(self.joint, reply.visual, pure=pure, all_letters=all_letters)
        return self.inspect(cells)

    def decode(
        self, model, value, question=None, *, history=(), partner=False, writer=None, pure=False, **kw
    ):
        """Standard photos follow the trained camera. Exact cells have a closed inverse.

        Supply a mixed writer to let the model generate addresses of
        original pictures, including ones outside every spelling table.
        """
        if self.joint is not model.joint:
            raise ValueError("Attach to the same model")
        if not isinstance(partner, bool) or (partner and writer is not None):
            raise ValueError("Select one generator")

        def read(v):
            if isinstance(v, (str, Tape, Folio)) or (isinstance(v, bytes) and v.startswith(MAGIC)):
                return self.inspect(v)
            if isinstance(v, bytes) and v.startswith(b"\x89PNG"):
                from .stream_folio import NotFolio

                try:
                    stream = Folio.read(v)
                except NotFolio:
                    return None
                return self.inspect(stream)
            return None

        units = read(value)
        ask = read(question)
        query = model.see(units.reading if units else value, ask.reading if ask else question, history)
        if writer is not None:
            raw = writer.answer(query, **kw)
        else:
            raw = (model.assisted if partner else model.native)(query, **kw)
        return Answer(ask, units, raw, self.display(raw, pure=pure))
