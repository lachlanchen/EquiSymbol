"""A line camera with delayed extraction of the original marks.

Keep each unrecognised bitmap in the proposal and the whole photographic
source behind it.  Equality keys are actual dimensions and RGBA bytes.
The camera, attention network, word bank and decoder are shared with
stream_camera.Reader. No per-document or inter-request result cache.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image
import torch

from radial.stream_folio import Folio, Glyph, SIDE, PIXELS
from . import stream_camera as live, turn_reader as turns
from .alphabet_attention import Pictured
from .visual_cache import identity


def _cuts(image, rects):
    return Folio(tuple(Glyph.from_image(image.crop(r)) for r in rects))


@dataclass(frozen=True, slots=True)
class Sheet:
    """One immutable view for answering, complete export and later editing."""

    _snapshot: Image.Image
    visual: Folio
    boxes: tuple[tuple[int, int, int, int], ...]
    inserted: tuple[int, ...]
    unrecognised: tuple[int, ...]

    @property
    def original(self):
        # A consumer can mark up its copy without changing future cuts.
        return self._snapshot.copy()

    def __len__(self):
        return len(self.visual)

    @property
    def source(self):
        return _cuts(self._snapshot, self.boxes)

    def region(self, i, j):
        if not 0 <= i < j <= len(self):
            raise ValueError("Invalid visual interval")
        return [list(r) for r in self.boxes[i:j]]

    def stream(self, i, j, *, proposed=False):
        if not 0 <= i < j <= len(self):
            raise ValueError("Invalid visual interval")
        if proposed:
            return Folio(self.visual.cells[i:j])
        return _cuts(self._snapshot, self.boxes[i:j])

    def export(self):
        return live.Observation(
            self.original, self.source, self.visual, self.boxes, self.inserted
        )

    def packets(self):
        yield from self.export().packets()


class Capture:
    """Validate the same bounds and proposals as the full cut table."""

    def __init__(self, register):
        self.marks = tuple(g.anonymous() for g in register)

    def __call__(self, reading):
        image = reading.original
        t = reading.cuts
        n = len(reading.visual)
        if not (
            isinstance(image, Image.Image)
            and isinstance(t, np.ndarray)
            and t.shape == (n, 6)
            and 1 <= n <= 4096
            and np.issubdtype(t.dtype, np.integer)
        ):
            raise ValueError("Expected one to 4096 located marks")
        x, y, r, b, k, gap = np.asarray(t, dtype=np.int64).T
        if not np.all(
            (x >= 0)
            & (y >= 0)
            & (r <= image.width)
            & (b <= image.height)
            & (r > x)
            & (b > y)
        ):
            raise ValueError("Mark outside the source image")
        if not np.all(
            (r - x <= SIDE) & (b - y <= SIDE) & ((r - x) * (b - y) <= PIXELS)
        ):
            raise ValueError("Expected a bounded image")
        if gap[0] or gap[-1] or not np.all((gap == 0) | ((gap == 1) & (k == 0))):
            raise ValueError("Unidentified interline mark")
        if not np.all((k >= -1) & (k < len(self.marks))):
            raise ValueError("Invalid class")
        boxes = tuple(map(tuple, t[:, :4].tolist()))
        photo = image.copy()
        cells = []
        for g, box, index in zip(reading.visual.cells, boxes, k.tolist(), strict=True):
            proposed = (
                self.marks[index] if index >= 0 else Glyph.from_image(photo.crop(box))
            )
            if g is not proposed and identity(g) != identity(proposed):
                raise ValueError("Optical view does not match the location record")
            cells.append(proposed)
        return Sheet(
            photo,
            Folio(tuple(cells)),
            boxes,
            tuple(np.flatnonzero(gap).tolist()),
            tuple(np.flatnonzero(k < 0).tolist()),
        )


def _area(bank):
    if sum(g.width * g.height for g in bank.cells) > 256_000_000:
        raise ValueError(
            "Expected nonempty parts, at most 262144 cells and 256 megapixels"
        )


class Indexed(turns.Page):
    """Share the measured shape table. Local labels still name the last occurrence."""

    def __init__(self, system, observed):
        self.system = system
        bank = observed.visual
        _area(bank)
        self.field, self.n, self.extra, self.photo = observed, len(bank), (), False
        names = [identity(g) for g in bank.cells]
        self.codes = {name: i for i, name in enumerate(names)}
        self.paper = np.fromiter(
            map(self.codes.__getitem__, names), np.int32, count=self.n
        )
        # The order and multiplicity in the optical batch matter for unknowns.
        # Do not merge, sort, pad or re-encode those crops.
        unique = {name: system._key(bank.cells[i]) for name, i in self.codes.items()}
        self.keys = np.fromiter(map(unique.__getitem__, names), np.uint16, count=self.n)
        self.optics = system.cache.lookup(
            system.language.writer.writer.camera, bank.cells
        )[0].to(system.device)


class Inquiry(live.Inquiry):
    def __init__(self, reader, session, seen):
        super().__init__(reader.sensor, session, seen)
        self.reader = reader

    def ask(self, question):
        with self.engine.lock:
            if isinstance(question, Sheet):
                seen = question
            elif live.picture(question):
                seen = self.reader.read(question)
            else:
                return super().ask(question)
            if len(seen) > 256:
                raise ValueError("Question longer than 256 marks")
            prompt = seen.visual
            if self.reader.indexed:
                _area(prompt)
                prompt = Pictured(prompt)
            answer = self.base.ask(prompt)
            self.last_picture = seen
            return answer


class Reader(live.Reader):
    """Wrap an existing line reader, sharing both weights and its execution lock."""

    def __init__(self, base, sensor, *, indexed=True):
        super().__init__(base, sensor)
        register = getattr(sensor, "register", None)
        self.capture = Capture(
            live.line_capture.symbols()[0] if register is None else register
        )
        self.indexed = indexed

    def read(self, source):
        with self.lock:
            block = next(self.sensor.read([live.photo(source)]))
            if block.reason or block.reading is None:
                raise ValueError(block.reason or "No readable line")
            return self.capture(block.reading)

    @torch.inference_mode()
    def open(self, source, *, control="live"):
        with self.lock:
            if control != "live" and (
                self.mode != "motion"
                or control not in ("cleared", "neutral", "reverse")
            ):
                raise ValueError("Unknown history intervention")
            if isinstance(source, Sheet):
                seen = source
            elif live.picture(source):
                seen = self.read(source)
            else:
                default = super().open(source, control=control)
                return Inquiry(self, default.base, default.observed)
            if self.indexed:
                core = turns.Sequence(self.base, Indexed(self.system, seen), control)
            else:
                core = self.base.open(seen.visual, control=control)
                page = core.page
                if page.n != len(seen) or page.field.original != seen.visual:
                    raise ArithmeticError("Page no longer aligned after visual input")
                page.field = live.Located(seen, page.field)
            return Inquiry(self, core, seen)
