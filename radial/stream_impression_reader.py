"""Keep provisional letter images separate from the original output tape."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .stream_folio import Folio
from .stream_shaping import Shaper, UnavailableOutline
from . import stream_glance_cpu as fast
from .stream_impression import expected

METHODS = ("original", "print", "colours", "independent", "marginal", "erased")


@dataclass(frozen=True)
class Page:
    source: Folio
    reprint: Folio
    chance: tuple[float, ...]

    def __post_init__(self):
        if (
            not isinstance(self.source, Folio)
            or not isinstance(self.reprint, Folio)
            or not (
                0 < len(self.source) == len(self.reprint) == len(self.chance)
                and all(0 <= x <= 1 for x in self.chance)
            )
        ):
            raise ValueError("Need aligned pictures and probabilities")


def render(shaper=None):
    """A bounded cache of single impressions. No input page or answer is retained."""
    font = Shaper() if shaper is None else shaper

    @lru_cache(maxsize=4096)
    def impression(c):
        if not isinstance(c, str) or len(c) != 1 or c == "\x00" or 0xD800 <= ord(c) <= 0xDFFF:
            return None
        try:
            cells = font(c).cells
        except UnavailableOutline:
            return None
        return cells.cells[0].anonymous() if len(cells) == 1 else None

    return impression


def prepare(page, stamp):
    """page is the *camera output* with method, box and suggested reading.

    Never take a user-provided label for a suggestion. For raw editable streams
    use from_ink, which strips both metadata and guesses.
    """
    if not isinstance(page, Folio) or not len(page):
        raise ValueError("Need a nonempty camera view")
    pictures = []
    chance = []
    for g in page.cells:
        if g.box is None and g.method == "layout" and g.text in (" ", "\n"):
            c = g.text
            p = 1.0
        elif g.box is not None and g.method in ("ink", "midpoint"):
            c = g.suggested
            p = g.confidence
            if p is None or not math.isfinite(p):
                p = 0.0
            p = max(0.0, min(1.0, float(p)))
        else:
            c = None
            p = 0.0
        form = stamp(c) if c is not None else None
        pictures.append(g.anonymous() if form is None else form.anonymous())
        chance.append(0.0 if form is None else p)
    return Page(page.strip_labels(), Folio(tuple(pictures)), tuple(chance))


def from_ink(page):
    ink = page.strip_labels()
    return Page(ink, ink, (0.0,) * len(page))


@dataclass(frozen=True)
class Features:
    original: fast.Observation
    printed: fast.Observation
    average: fast.Observation
    approx: np.ndarray

    def view(self, mode):
        if mode == "marginal":
            return self.average
        if mode == "original":
            return self.original
        if mode == "print":
            return self.printed
        if mode == "colours":
            return self.average._replace(margins=self.printed.margins)
        if mode == "independent":
            return self.average._replace(margins=self.approx)
        if mode == "erased":
            obs = self.average
            erased = obs.pictures.copy()
            erased[: obs.query] = 0
            positions = obs.margins.copy()
            positions[:, 8:] = 0
            return obs._replace(pictures=erased, margins=positions)
        raise ValueError("Unknown impression")

    def difference(self):
        exact = self.average.margins[:, 8:]
        approx = self.approx[:, 8:]
        return dict(
            fields=int(np.count_nonzero(exact != approx)), maximum=float(np.abs(exact - approx).max())
        )


def features(reader, question, page):
    question = question.strip_labels()
    x = reader.observe(question, page.source)
    y = reader.observe(question, page.reprint)
    col = len(question)
    # Expand before mixing. Each occurrence may have a different confidence.
    original = x.pictures[x.index]
    printed = y.pictures[y.index]
    mean = original.copy()
    p = np.asarray(page.chance, dtype=np.float64)[:, None]
    mean[col:] = original[col:].astype(np.float64) * (1 - p) + printed[col:].astype(np.float64) * p
    keys = (tuple(fast.key(g) for g in f.cells) for f in (question, page.source, page.reprint))
    actual, control = expected(*keys, page.chance)
    expected_fields = x.margins.copy()
    approx = expected_fields.copy()
    expected_fields[:, 8:] = actual
    approx[:, 8:] = control
    avg = fast.Observation(mean, np.arange(len(mean), dtype=np.int32), col, expected_fields)
    return Features(x, y, avg, approx)


class Reader:
    def __init__(self, selector, *, shaper=None):
        self.selector = selector
        self.shaper = shaper or Shaper()
        self.stamp = render(self.shaper)

    @classmethod
    def load(cls, pin, **kwargs):
        return cls(fast.Reader.load(pin, **kwargs))

    def measurements(self, question, page):
        if isinstance(question, str):
            question = self.shaper(question).cells
        return features(self.selector, question, page)

    def select(self, question, page, mode="marginal"):
        if isinstance(page, Folio):
            page = from_ink(page)
        observed = self.measurements(question, page)
        return fast.decode(self.selector.logits(observed.view(mode)), page.source)


def scan(image, sensor, breaks, layout):
    """Offline, local optical input. No vocabulary model is used for answering."""
    from .stream_capture import cut
    from .stream_vision import image_from
    from .stream_page_reading import resolve

    photo = image_from(image)
    capture = cut(photo, sensor(photo), breaks)
    capture.verify()
    if not len(capture.folio):
        raise ValueError("No visual observations")
    positions = tuple(resolve(layout, capture.folio, "learned").mapping.positions)
    return capture, capture.folio.take(positions), positions


def camera():
    from .stream_image_input import Optical, Breaks
    from . import stream_page_reading as reading
    from .read_lines import MODEL

    return Optical.load(), Breaks(), reading.layout.Model.load(reading.PIN, MODEL / "flow")
