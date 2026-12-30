"""Read the visual stream once and keep a way back to every source pixel.

The language layer sees anonymous glyphs. It never needs to turn the proposed
reading into text to choose an answer. The original, the camera's proposal
and any later input made from them remain distinct.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from PIL import Image
import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph
from . import line_capture, paper_search, paper_reader
from . import turn_reader as body
from .document_eye.pages import photo
from .visible_reply import Carrier


@dataclass(frozen=True, slots=True)
class Observation:
    """Original crop and model view at each position. Coordinates are half open."""

    original: Image.Image
    source: Folio
    visual: Folio
    boxes: tuple[tuple[int, int, int, int], ...]
    inserted: tuple[int, ...]

    def __len__(self):
        return len(self.visual)

    def region(self, i, j):
        if not 0 <= i < j <= len(self):
            raise ValueError("Invalid visual interval")
        return [list(box) for box in self.boxes[i:j]]

    def stream(self, i, j, *, proposed=False):
        if not 0 <= i < j <= len(self):
            raise ValueError("Invalid visual interval")
        return Folio((self.visual if proposed else self.source).cells[i:j])

    def packets(self):
        for view in (self.source, self.visual):
            reply = Carrier.make(lexicon(), view)
            if reply.corrections or reply.ink != view:
                raise ArithmeticError("Source did not survive the image transport")
            yield reply

    @classmethod
    def from_reading(cls, capture, *, register=None):
        picture = capture.original
        table = capture.cuts
        if (
            not isinstance(picture, Image.Image)
            or not isinstance(table, np.ndarray)
            or table.shape != (len(capture.visual), 6)
        ):
            raise ValueError("Expected an observed strip")
        if not 1 <= len(table) <= 4096 or not np.issubdtype(table.dtype, np.integer):
            raise ValueError("Expected one to 4096 located marks")
        x, y, r, b, code, gap = table.T
        if not np.all(
            (x >= 0)
            & (r <= picture.width)
            & (y >= 0)
            & (b <= picture.height)
            & (x < r)
            & (y < b)
        ):
            raise ValueError("Mark outside the source image")
        if not np.all((gap == 0) | ((gap == 1) & (code == 0))) or gap[0] or gap[-1]:
            raise ValueError("Unidentified interline mark")
        bounds = tuple(tuple(map(int, s[:4])) for s in table)
        src = Folio(tuple(Glyph.from_image(picture.crop(rect)) for rect in bounds))
        proposals = capture.visual.strip_labels()
        if register is None:
            register = line_capture.symbols()[0]
        for i, k in enumerate(map(int, code)):
            if not -1 <= k < len(register):
                raise ValueError("Invalid class")
            if proposals.cells[i] != (register[k] if k >= 0 else src.cells[i]):
                raise ValueError("Optical view does not match the location record")
        return cls(
            picture, src, proposals, bounds, tuple(map(int, np.flatnonzero(gap)))
        )


def camera(device="cpu"):
    return line_capture.Camera.load(paper_search.ENGINE, paper_search.LINE, device)


def observe(sensor, source):
    """Input an ordinary picture. No word boundaries, captions or hints required."""
    image = photo(source)
    block = next(sensor.read([image]))
    if block.reason or block.reading is None:
        raise ValueError(block.reason or "No readable line")
    return Observation.from_reading(
        block.reading, register=getattr(sensor, "register", None)
    )


def picture(raw):
    return isinstance(raw, Image.Image) or (
        isinstance(raw, bytes) and not raw.startswith((b"eqglyph\x01", b"<"))
    )


@dataclass(frozen=True)
class Located:
    """Expose immutable visual addresses alongside the body's own representation."""

    observed: Observation
    underlying: object

    @property
    def original(self):
        return self.observed.original

    def __len__(self):
        return len(self.observed)

    def region(self, i, j):
        return self.observed.region(i, j)

    def stream(self, i, j, *, proposed=False):
        return (
            self.underlying.stream(i, j, proposed=True)
            if proposed
            else self.observed.stream(i, j)
        )


class Inquiry:
    def __init__(self, sensor, session, observed):
        self.sensor = sensor
        self.base = session
        self.engine = session.engine
        self.observed = observed
        self.last_picture = None

    @property
    def count(self):
        return self.base.count

    def reset(self):
        self.base.reset()
        self.last_picture = None

    def ask(self, question):
        with self.engine.lock:
            found = None
            if isinstance(question, Observation):
                found = question
            elif picture(question):
                found = observe(self.sensor, question)
            if found is not None:
                if len(found) > 256:
                    raise ValueError("Question longer than 256 marks")
                question = found.visual
            answer = self.base.ask(question)
            self.last_picture = found
            return answer


class Reader:
    """Share Root across visual pages, typed text, symbol IDs and EQG streams."""

    def __init__(self, base, sensor):
        self.base = base
        self.sensor = sensor
        self.mode = base.mode
        self.words = base.words
        self.system = base.system
        self.lock = base.lock

    @classmethod
    def load(cls, *, device="cpu", shared=None, sensor=None, graphs=False):
        if shared is None:
            root = body.DEFAULT.parent / "marked-evidence/root"
            shared = body.Reader.load(
                sha256=paper_reader.ROOT, root=root, device=device, graphs=graphs
            )
        if shared.mode != "words" or len(shared.words) != 8:
            raise ValueError("This interface uses the eight-choice page reader")
        return cls(shared, camera(device) if sensor is None else sensor)

    @torch.inference_mode()
    def open(self, source, *, control="live"):
        with self.lock:
            seen = (
                source
                if isinstance(source, Observation)
                else observe(self.sensor, source)
                if picture(source)
                else None
            )
            session = self.base.open(
                source if seen is None else seen.visual, control=control
            )
            if seen is not None:
                page = session.page
                if page.n != len(seen) or page.field.original != seen.visual:
                    raise ArithmeticError("Page no longer aligned after visual input")
                page.field = Located(seen, page.field)
            return Inquiry(self.sensor, session, seen)

    def read(self, source):
        with self.lock:
            return observe(self.sensor, source)
