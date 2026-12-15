"""One photograph, two aligned visual streams. Text attachment is always optional."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256

import numpy as np
import torch

from radial.ilm.alphabet import Hit
from radial.ilm.language import Tape, Lens
from radial.ilm.paper import photo, BookInput
from radial.ilm.quotation import quote
from radial.ilm.tokens import lexicon
from radial.ilm import line_net as net, line_geometry as layout, line_boxes as cuts
from radial.stream_folio import Glyph, Folio, LIMIT, PIXELS
from radial.stream_scroll_input import Document
from . import code
from .optics import press, UNTIED
from .relations import alphabet

DIRECT_MIN = 0.9
MAX_BANDS = 512
MAX_NORMALIZED = 262144
MAX_CELLS = 32768


@dataclass(frozen=True)
class Decision:
    """A local optical choice. A zero slot means paper. None keeps original ink."""

    time: int
    center: float
    advance: float
    presence: float
    space: float
    digits: tuple[int, ...]
    errors: int | None
    confidence: float
    local: int | None
    uncertain: bool
    optical: Hit | None = None

    @property
    def slot(self):
        return self.optical.position + 1 if UNTIED.accepts(self.optical) else self.local


class _Acceptance:
    @staticmethod
    def accepts(h):
        return h is not None and h.slot is not None


def _packed(cells):
    """Allocate an unlabeled stream without copying any pixels or making a second transcript."""
    at = area = 0
    parts = []

    def segment(j):
        f = Folio(cells[at:j])
        return dict(start=at, stop=j, kind="stream", visual=f.fingerprint)

    for i, g in enumerate(cells):
        if i - at >= LIMIT or area + g.width * g.height > PIXELS:
            parts.append(segment(i))
            at = i
            area = 0
        area += g.width * g.height
    parts.append(segment(len(cells)))
    return Tape(Document(cells, tuple(parts), (None,) * len(cells)))


@dataclass(frozen=True)
class Reading:
    """Both tapes accept identical positional addresses. Only the original carries boxes."""

    original: Tape
    hits: tuple[Decision, ...]
    register: tuple[Glyph, ...]

    def __post_init__(self):
        if len(self.original) != len(self.hits) or not self.hits:
            raise ValueError("One decision per visible rectangle")
        if any(h.slot is not None and not (0 <= h.slot < len(self.register)) for h in self.hits):
            raise ValueError("Invalid visual slot")

    @property
    def alignment(self):
        return self

    @property
    def gate(self):
        return _Acceptance

    @cached_property
    def working(self):
        return _packed(
            tuple(
                self.register[h.slot] if h.slot is not None else raw
                for h, raw in zip(self.hits, self.original.cells, strict=True)
            )
        )

    @property
    def projection(self):
        """Best effort after recognition. Retain holes and use the picture when unknown."""
        glyphs = lexicon()
        return Lens(
            tuple(
                None if h.slot is None else glyphs.known(g)
                for g, h in zip(self.working.cells, self.hits, strict=True)
            )
        )

    def quote(self, start, stop):
        return quote(self.original, start, stop)

    def restore(self, reference):
        if reference.question not in (self.working.visual, self.original.visual):
            raise ValueError("This reference has a different visual question")
        return self.quote(reference.address.left, reference.address.right)

    def visit(self, reader, *, original=False):
        if not isinstance(original, bool):
            raise TypeError("Select a visual view")
        return reader.visit(self.original if original else self.working)

    def consult(self, edition):
        """Run the same dictionary pointer without passing any text or a title hint."""
        from .edition import Consultation

        return Consultation(self.visit(edition.reader), self)


def decisions(centers, logits, *, flat):
    """Decode at the selected centers only. A nearby codeword can still be the wrong glyph."""
    k = len(centers)
    expect = net.ALPHABET if flat else code.WIDTH * code.BASE
    if logits.shape != (k, expect) or not torch.isfinite(logits).all():
        raise ValueError("Expected one finite set of decisions per detected center")
    if flat:
        conf, key = logits.float().softmax(1).max(1)
        codes = [()] * k
        slots = key.tolist()
        distance = [None] * k
    else:
        log = logits.float().view(k, code.WIDTH, code.BASE).log_softmax(-1)
        peak, key = log.max(-1)
        conf = peak.mean(-1).exp()
        raw = key.cpu().numpy()
        slots, distance = code.decode(raw, size=net.ALPHABET)
        codes = map(tuple, raw.tolist())
    for t, c, delta, prob, v in zip(centers, codes, distance, conf.tolist(), slots, strict=True):
        # A gap is a decision by the shared spatial head. The class head also sees gaps.
        local = 0 if t.space > 0.5 else (int(v) if v > 0 else None)
        uncertain = local != 0 and (local is None or prob < DIRECT_MIN or delta == 2)
        yield Decision(
            t.index,
            t.x,
            t.advance,
            t.mass,
            t.space,
            c,
            None if delta is None else int(delta),
            prob,
            local,
            bool(uncertain),
        )


def measure(im):
    gray = layout.ink(im)
    intervals = layout.bands(gray)
    if len(intervals) > MAX_BANDS:
        raise ValueError("Too many lines for one screen")
    bands = []
    size = 0
    for top, bottom in intervals:
        region = layout.normalize_line(gray, top, bottom)
        size += region.picture.width
        if size > MAX_NORMALIZED:
            raise ValueError("Screen exceeds normalized line budget")
        bands.append(region)
    if not bands:
        raise ValueError("No lines detected")
    return np.asarray(gray), bands


class LineReader:
    """Detect the whole line first. Optional fallback matches just the uncertain original crops."""

    def __init__(self, path, pin, *, device="cpu", reference=None, index=None):
        self.net = net.load(path, pin, device=device)
        self.pin = pin
        self.device = device
        canonical = press() if reference is None else reference
        if (
            not isinstance(canonical, Tape)
            or len(canonical) != net.ALPHABET - 1
            or any(v is not None for v in canonical.doc.readings)
        ):
            raise ValueError("A complete, anonymous reference in the trained order is required")
        if index is not None and index.references[0].fingerprint != canonical.fingerprint:
            raise ValueError("Optical and neural alphabets differ")
        self.reference = canonical
        self.register = BookInput("trained").stream(" ").blind().cells + canonical.cells
        self._index = index

    @cached_property
    def index(self):
        return self._index if self._index is not None else alphabet(self.reference, device=self.device)

    @torch.no_grad()
    def local(self, source):
        """Measure a horizontal page, keeping the original RGBA pixel coordinates."""
        im = photo(source)
        pixels = sha256(im.tobytes()).hexdigest()
        ink, bands = measure(im)
        hits = []
        rects = []
        heads = []
        # Keep padding outside the field of view. Each line can have a different aspect ratio.
        for line, b in enumerate(bands):
            raw = np.array(b.picture)
            x = torch.as_tensor(raw, device=self.device, dtype=torch.float32)[None] / 255.0
            rows, field = self.net(x)
            points = cuts.centers(rows[0].cpu().numpy())
            if not points:
                continue
            if len(rects) + len(points) > MAX_CELLS:
                raise ValueError("Too many recovered cells")
            boxes = cuts.boxes(b, points, ink)
            positions = [p.index for p in points]
            choices = self.net.classify(field[0, positions])
            hits.extend(decisions(points, choices, flat=self.net.flat))
            heads.append((line, len(rects), boxes))
            rects.extend(boxes)
        if not hits:
            raise ValueError("No glyphs detected")
        area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects)
        if area > PIXELS * 2:
            raise ValueError("Excessive area of measured cells")
        cells = tuple(Glyph.from_image(im.crop(r)) for r in rects)
        records = []
        for line, left, boxes in heads:
            for j in range(0, len(boxes), LIMIT):
                start = left + j
                stop = left + min(j + LIMIT, len(boxes))
                piece = Folio(cells[start:stop])
                records.append(
                    dict(
                        kind="image",
                        original=0,
                        start=start,
                        stop=stop,
                        boxes=boxes[j : j + LIMIT],
                        origins=list(range(start, stop)),
                        source=pixels,
                        visual=piece.fingerprint,
                        line=line,
                        mode="lines",
                        size=im.size,
                        preview=im.size,
                        tilt=0.0,
                        view="centers",
                    )
                )
        return Reading(
            Tape(Document(cells, tuple(records), (None,) * len(cells))), tuple(hits), self.register
        )

    def refine(self, reading):
        if reading.register is not self.register:
            raise ValueError("Use the reader that measured the original")
        ids = [j for j, h in enumerate(reading.hits) if h.uncertain]
        if not ids:
            return reading
        queries = _packed(tuple(reading.original.cells[i] for i in ids))
        hits = list(reading.hits)
        for i, h in zip(ids, self.index.align(queries).hits, strict=True):
            hits[i] = replace(hits[i], optical=h)
        return Reading(reading.original, tuple(hits), self.register)

    def read(self, source, *, match=True):
        if not isinstance(match, bool):
            raise TypeError("Select a visual view")
        v = self.local(source)
        return self.refine(v) if match else v
