"""A reusable visual page with reversible, position-specific interventions.

An edit replaces one visual observation. The remaining optical distributions
are unchanged. Only the question and answer computation has to run again.
Keying a shape for equality uses its raster and dimensions, never its name.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
import numpy as np
from PIL import Image
import torch
from radial.stream_folio import Folio, Glyph
from . import open_page as opened
from .alphabet_attention import AlphabetReader, QuestionInput
from .visual_features import FeatureReader
from .vision import _framed
from .uncertain_page import Observation
from .visual_cache import identity
from .visual_runs import MAX_CELLS, expected
from .evidence import Policy, EvidenceReader, summarize, validate


def _bounds(i, j, n):
    if any(isinstance(a, bool) or not isinstance(a, int) for a in (i, j)) or not 0 <= i < j <= n:
        raise ValueError("A nonempty region must be contained in the page")


@dataclass(frozen=True)
class _Fixed:
    original: Folio
    working: Folio
    boxes: tuple | None = None

    def __post_init__(self):
        if self.boxes is not None and len(self.boxes) != len(self.original):
            raise ValueError("Keep one box per measured crop")
        if not len(self.original) or len(self.original) != len(self.working):
            raise ValueError("Keep the source aligned")

    def __len__(self):
        return len(self.working)

    def region(self, i, j):
        _bounds(i, j, len(self))
        return None if self.boxes is None else [list(b) for b in self.boxes[i:j]]

    def stream(self, i, j, *, proposed=False):
        _bounds(i, j, len(self))
        face = self.working if proposed else self.original
        return Folio(face.cells[i:j])


@dataclass(frozen=True)
class Layer:
    """Both views have the same ordinal and point back to the original page."""

    base: object
    changes: tuple = ()

    def __len__(self):
        return len(self.base)

    def region(self, i, j):
        return self.base.region(i, j)

    def stream(self, i=0, j=None, *, proposed=False):
        j = len(self) if j is None else j
        _bounds(i, j, len(self))
        raw = self.base.stream(i, j, proposed=proposed)
        if not proposed or not self.changes:
            return raw
        cells = list(raw.cells)
        for position, glyph in self.changes:
            if i <= position < j:
                cells[position - i] = glyph
        return Folio(tuple(cells))

    def replace(self, position, mark):
        if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(self):
            raise ValueError("Position outside page")
        values = dict(self.changes)
        if mark is None:
            values.pop(position, None)
        elif isinstance(mark, Glyph):
            values[position] = mark.anonymous()
        else:
            raise TypeError("Supply a single glyph or None to remove an edit")
        return Layer(self.base, tuple(sorted(values.items())))


def _classes(query, keep):
    """Give each distinct optical class exactly one inner product.

    A GEMM may accumulate the last columns differently from a full block.
    Expand duplicate references only after the probability calculation.
    Unregistered pictures are not the blank class.
    """
    label = query.masked_fill(~keep, -1)
    distinct, inverse = label.unique(sorted=True, return_inverse=True)
    return distinct.clamp_min(0), distinct >= 0, inverse


class _PageReader(AlphabetReader):
    def _moments(self, states, gaps, query, keep, recover):
        if not recover or self.device.type == "cuda":
            return super()._moments(states, gaps, query, keep, recover)
        q, k, index = _classes(query, keep)
        result, winner, mean = super()._moments(states, gaps, q, k, True)
        col = result[3:][index.numpy()]
        return np.concatenate((result[:3], col)), winner, mean


def _intervene(probs, mean, question, changes, reader):
    """Splice point observations into a soft page and recompute match columns."""
    fixed = Folio(tuple(g for _, g in changes))
    positions = [i for i, _ in changes]
    _, _, _, emb = reader._question(fixed)
    data = mean.clone()
    data[positions] = emb.to(data.dtype)
    match = probs.copy()
    # Even unknown shapes can agree. Assign distinct local labels so that
    # repeated query pictures and all original posterior entries agree.
    keys = [identity(g) for g in question.cells]
    groups = {}
    labels = np.array([groups.setdefault(k, len(groups)) for k in keys], dtype="i4")
    for i, g in changes:
        match[:, i] = labels == groups.get(identity(g), -1)
    return data, expected(labels, match)


@dataclass(frozen=True)
class Page:
    field: Layer
    engine: EvidenceReader
    _open: opened.OpenPage | None = None

    def __len__(self):
        return len(self.field)

    def glyphs(self, *, original=False):
        return self.field.stream(proposed=not original)

    def replace(self, position, glyph):
        """Return a new view. None restores the camera's original estimate."""
        return replace(self, field=self.field.replace(position, glyph))

    @torch.inference_mode()
    def _optical(self, question):
        reader = self.engine.reader
        q = reader.model.prepare(question).working.visual
        if not 0 < len(q) or len(q) + len(self) > MAX_CELLS:
            raise ValueError("Complete request exceeds the reading window")
        labels, query, keep, head = reader._question(q)
        state = self._open._state
        if reader.device.type == "cuda":
            with torch.cuda.device(reader.device):
                m = opened._look_cuda(state, reader.keys, reader.scale, query, keep)
        else:
            query, keep, index = _classes(query, keep)
            distinct = opened._look(state, reader.keys, reader.scale, query, keep)
            m = distinct.index_select(0, index)
        p = m.cpu().numpy()
        if self.field.changes:
            mean, layout = _intervene(p, state.mean, q, self.field.changes, reader)
        else:
            mean, layout = state.mean, expected(labels, p)
        return Observation(self.field, q, head, None, mean, None, layout, reader.empty)

    @torch.inference_mode()
    def proposal(self, question):
        if self._open is not None:
            obs = self._optical(question)
            return self.engine.propose(obs)
        reader = self.engine.reader
        q = reader.model.prepare(question).working.visual.strip_labels()
        n = len(q) + len(self)
        if not len(q) or n > MAX_CELLS:
            raise ValueError("Complete request exceeds the reading window")
        data = reader.reader.observe([(q, self.glyphs())])
        with torch.autocast(
            reader.device.type, dtype=torch.bfloat16, enabled=reader.device.type == "cuda"
        ):
            logits = reader.net(data.page, data.bank)
        result = summarize(logits.float(), data.page.sizes)
        return validate(result[0].tolist(), len(q), n)

    def ask(self, question):
        """One model decision. No transcription, preliminary answer or menu."""
        return self.engine.policy.choose(self, self.proposal(question))

    def write(self, question, *, maximum=128, pictures_only=False):
        """The writer sees the working glyph stream and uses its own stopping law."""
        model = self.engine.reader.language
        return model.write(question, source=self.glyphs(), maximum=maximum, pictures_only=pictures_only)

    def complete(self, sites, *, pictures_only=False):
        return self.engine.reader.language.complete(self.glyphs(), sites, pictures_only=pictures_only)


class _Separated:
    def __init__(self, language):
        self.language = language
        self.reader = language.context
        self.net = language.context.layer
        self.device = language.context.device
        self.model = QuestionInput(language)


def _frame_or_image(raw):
    """Keep grayscale bytes on the compact decoder. A frame has coloured ticks."""
    if isinstance(raw, bytes) and 0 < len(raw) <= 24 << 20:
        with Image.open(BytesIO(raw)) as header:
            if header.mode in ("1", "L", "LA", "I", "I;16", "F"):
                return raw
    view = opened.image(raw)
    return Folio.read(view) if _framed(view) else view


class Session:
    """One loaded visual model with a policy chosen for that checkpoint.

    The default always proposes a quotation. A missing-evidence threshold
    requires separate calibration. Use serial calls on a single instance.
    """

    def __init__(self, model, *, policy=Policy("always", None), capture=False):
        if not isinstance(policy, Policy):
            raise TypeError("Expected a calibrated or unconditional selection policy")
        self.model = model
        self.soft = isinstance(model.layer.eye, FeatureReader)
        camera = _PageReader(model) if self.soft else _Separated(model)
        self.engine = EvidenceReader(camera, policy, capture=capture and self.soft)

    def open(self, *source):
        """Open a photo, a typed or token source, a glyph stream, or a mixture."""
        photo = len(source) == 1 and (
            isinstance(source[0], Image.Image)
            or (isinstance(source[0], bytes) and not source[0].startswith((b"<", b"eqglyph\x01")))
        )
        boxes = None
        if photo and self.soft:
            view = _frame_or_image(source[0])
            if not isinstance(view, Folio):
                page = opened.open_page(self.engine.reader, view)
                return Page(Layer(page.field), self.engine, page)
            source = (view,)
        if photo and not self.soft:
            observed = self.model.layer.separate(source[0])
            if not isinstance(observed, Folio):
                boxes = tuple(
                    tuple(b) for segment in observed.original.doc.index for b in segment["boxes"]
                )
            source = (observed,)
        scene = self.model.prepare(*source)
        field = _Fixed(scene.original.visual.strip_labels(), scene.working.visual.strip_labels(), boxes)
        return Page(Layer(field), self.engine)
