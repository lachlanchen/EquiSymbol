"""Answer from an uncut image with optical uncertainty preserved through projection.

The field retains every detected box and the original bitmap. Only the answer
needs to be copied immediately. field.stream() materializes every original
cell, and field.stream(proposed=True) returns a separately editable reading.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps
import torch

from radial.ilm import line_geometry as geometry
from radial.ilm.language import Lens
from radial.ilm.paper import photo
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio, size_ok, PIXELS
from .context_reader import optical
from .visual_cache import identity
from .visual_features import FeatureReader, pack, MIN_POSTERIOR, MAX_VECTORS
from .visual_moments import Attention, Bands, MODES
from .visual_runs import detect, expected, MAX_CELLS, kernels
from .lines import MAX_BANDS, MAX_CELLS as MAX_OUTPUT, MAX_NORMALIZED


def image(raw):
    """Keep an unrotated, opaque grayscale original in one channel until citation."""
    if isinstance(raw, bytes) and 0 < len(raw) <= 24 << 20:
        with Image.open(BytesIO(raw)) as im:
            if (
                im.mode == "L"
                and size_ok(*im.size)
                and getattr(im, "n_frames", 1) == 1
                and "transparency" not in im.info
                and not im.getexif().get(274, 0)
            ):
                im.load()
                return im.copy()
    return photo(raw)


def prepare(im):
    if im.mode == "L":
        a = np.asarray(im)
        border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
        gray = ImageOps.invert(im) if np.median(border) >= 127 else im
    else:
        gray = geometry.ink(im)
    ranges = geometry.bands(gray)
    if not 1 <= len(ranges) <= MAX_BANDS:
        raise ValueError("No valid sequence of lines")
    bands = []
    width = 0
    for a, b in ranges:
        line = geometry.normalize_line(gray, a, b)
        width += line.picture.width
        if width > MAX_NORMALIZED:
            raise ValueError("Page too wide")
        bands.append(line)
    return np.asarray(gray), bands


@dataclass(frozen=True)
class Field:
    """Lazy, position-preserving alignment of original and proposed pictures."""

    original: Image.Image
    boxes: np.ndarray
    choices: np.ndarray
    confidence: np.ndarray
    register: tuple

    def __len__(self):
        return len(self.boxes)

    def region(self, i, j):
        if not 0 <= i < j <= len(self):
            raise ValueError("Invalid citation")
        return self.boxes[i:j].tolist()

    def stream(self, i=0, j=None, *, proposed=False):
        j = len(self) if j is None else j
        if not 0 <= i < j <= len(self):
            raise ValueError("Invalid citation")
        return Folio(
            tuple(
                self.register[int(c)]
                if proposed and c >= 0
                else Glyph.from_image(self.original.crop(box))
                for c, box in zip(self.choices[i:j], self.region(i, j), strict=True)
            )
        )


@dataclass(frozen=True)
class Reply:
    evidence: Folio
    visual: Folio
    left: int
    right: int
    probability: float
    field: Field

    @property
    def boxes(self):
        return self.field.region(self.left, self.right)

    def spelling(self):
        # Spelling is attempted only after selection and extraction of the picture.
        names = lexicon()
        return Lens(tuple(names.known(g) for g in self.visual.cells))


@dataclass(frozen=True)
class Observation:
    field: Field
    question: Folio
    head: torch.Tensor | None
    point: torch.Tensor | None
    mean: torch.Tensor | None
    hard: np.ndarray | None
    expected: np.ndarray | None
    empty: torch.Tensor

    def positions(self, mode="runs", *, erase=False):
        if mode not in MODES:
            raise ValueError("Choose point, mean or runs")
        if self.head is None:
            raise ValueError("Combined length exceeds the reading window")
        page = self.point if mode == "point" else self.mean
        a = self.head
        layout = self.expected if mode == "runs" else self.hard
        if page is None or layout is None:
            raise ValueError("Use observe(controls=True) for the point or mean comparison")
        if erase:
            a = self.empty.expand(len(self.question), -1)
            layout = layout.copy()
            layout[:, 8:] = 0
        return torch.cat([a, page], 0), layout

    def answer(self, attention, mode="runs", *, erase=False):
        a, b, p = attention(*self.positions(mode, erase=erase), len(self.question))
        observed = self.field.stream(a, b)
        cells = tuple(
            self.field.register[int(j)] if j >= 0 else g
            for j, g in zip(self.field.choices[a:b], observed.cells, strict=True)
        )
        return Reply(observed, Folio(cells), a, b, p, self.field)


def moments(probability, table, query, known):
    """Moments sufficient for both embedding and exact expected repeated runs.

    Each column of the returned matrix refers to one *position* of the fixed
    question, including duplicates. A visual class appears at most once in
    each marginalization, regardless of how often the question used it.
    """
    weight = probability.to(table.dtype)
    x = weight @ table
    same = probability.index_select(1, query).masked_fill(~known[None, :], 0)
    return x, same


class Reader:
    """One visual model. Frozen tensors may be shared with its writer.

    The optional CUDA graphs use fixed workspaces. Serialize calls on each
    instance. They may be disabled without changing the learned weights.
    """

    @torch.inference_mode()
    def __init__(self, model, *, capture=False):
        camera = model.layer.eye
        if not isinstance(camera, FeatureReader):
            raise ValueError("Load a feature camera before constructing an uncertainty reader")
        self.model = model
        self.reader = model.context
        self.net = self.reader.layer
        self.device = self.reader.device
        self.eye = camera.net
        self.space = camera.space
        self.bands = Bands(camera.net, self.device)
        self.attention = Attention(self.net, capture=capture)
        self.kernels = kernels()[1]
        self.register = self.space.register
        slots = self.space.slots.cpu().tolist()
        self.known = {identity(self.register[i]): j for j, i in enumerate(slots)}
        if len(self.known) != len(slots) or slots[0] != 0:
            raise ValueError("Visual index disagrees with the measured classes")
        rows = self.space.observations.index_select(0, self.space.slots)
        self.embeddings = self.net.encoder.optical(rows)
        self.empty = self.net.encoder.optical(torch.zeros_like(rows[:1]))
        # Only matrix products use reduced precision. Normalize all class
        # weights in float32, including those outside the current question.
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.keys = self.space.keys.to(dtype)
        self.values = self.embeddings.to(dtype)
        self.scale = self.eye.scale()
        self.aux_bytes = self.bands.bytes + sum(
            x.element_size() * x.numel() for x in (self.embeddings, self.empty)
        )
        for alias, source in ((self.keys, self.space.keys), (self.values, self.embeddings)):
            if alias.data_ptr() != source.data_ptr():
                self.aux_bytes += alias.element_size() * alias.numel()

    def _question(self, q):
        labels = np.asarray([self.known.get(identity(g), -1) for g in q.cells], dtype=np.int32)
        ix = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        keep = ix >= 0
        query = ix.clamp_min(0)
        rows = self.embeddings.index_select(0, query)
        unknown = np.flatnonzero(labels < 0)
        if len(unknown):
            fresh = optical(self.reader.eye, [q.cells[i] for i in unknown])
            rows[torch.as_tensor(unknown, device=self.device)] = self.net.encoder.optical(
                fresh.to(self.device)
            )
        return labels, query, keep, rows

    def _centers(self, im):
        ink, bands = prepare(im)
        geometry = []
        fields = []
        for i, block in pack(bands):
            loc, states = self.bands(block)
            sub = bands[i : i + len(block)]
            boxes = detect(sub, loc.cpu().numpy(), ink)
            if not len(boxes):
                continue
            pos = torch.as_tensor(boxes[:, :2].copy(), device=self.device, dtype=torch.long)
            fields.append(states[pos[:, 0], pos[:, 1]])
            geometry.append(boxes[:, 2:])
        if not fields:
            raise ValueError("No detected centers")
        regions = np.concatenate(geometry)
        size = regions[:, 3:5].astype("i8") - regions[:, 1:3]
        if len(regions) > MAX_OUTPUT or size.prod(1).sum() > 2 * PIXELS:
            raise ValueError("Excessive crop count or area")
        return regions[:, 1:].copy(), regions[:, 0].astype(bool), torch.cat(fields).float()

    def _moments(self, states, gaps, query, keep, recover):
        ids = []
        probs = []
        embeddings = []
        agreements = []
        for begin in range(0, len(states), MAX_VECTORS):
            end = min(begin + MAX_VECTORS, len(states))
            keys = self.eye.key(states[begin:end]).to(self.keys.dtype)
            logits = (keys @ self.keys.T).float() * self.scale
            p = logits.softmax(-1)
            # The location channel fixes gaps before contextual reading.
            gap = gaps[begin:end]
            p.masked_fill_(gap[:, None], 0)
            p[:, 0] = torch.where(gap, 1.0, p[:, 0])
            a, b = p.max(-1)
            ids.append(b)
            probs.append(a)
            if recover:
                v, same = moments(p, self.values, query, keep)
                embeddings.append(v.float())
                agreements.append(same)
        which = torch.cat(ids)
        confidence = torch.cat(probs)
        slots = self.space.slots.index_select(0, which)
        selected = ((slots > 0) & (confidence >= MIN_POSTERIOR)) | gaps
        display = slots.masked_fill(~selected, -1)
        transport = torch.stack([which.float(), display.float(), confidence], 0)
        if recover:
            # One transfer to the host. Only match information (O(q*n))
            # and confidence leave the GPU, never the full posterior matrix.
            transport = torch.cat([transport, torch.cat(agreements).T], 0)
        sent = transport.cpu().numpy()
        if not np.isfinite(sent).all():
            raise ArithmeticError("Invalid field of glyphs")
        return sent, which, torch.cat(embeddings) if recover else None

    @torch.inference_mode()
    def observe(self, question, source, *, controls=True):
        q = self.model.prepare(question).working.visual
        if not 1 <= len(q) < MAX_CELLS:
            raise ValueError("Use a nonempty question fitting within the reading window")
        im = image(source)
        boxes, gap, states = self._centers(im)
        fits = len(q) + len(boxes) <= MAX_CELLS
        labels, query, keep, head = self._question(q)
        transfer, winner, mean = self._moments(
            states, torch.as_tensor(gap, device=self.device), query, keep, fits
        )
        selected = transfer[1].astype("i4")
        confidence = transfer[2].copy()
        confidence[gap] = 1
        field = Field(im, boxes, selected, confidence, self.register)
        if not fits:
            return Observation(field, q, None, None, None, None, None, self.empty)
        soft = expected(labels, transfer[3:])
        if controls:
            point = self.embeddings.index_select(0, winner)
            hard = expected(labels, labels[:, None] == transfer[0][None, :])
        else:
            point = hard = None
        return Observation(field, q, head, point, mean, hard, soft, self.empty)

    @torch.inference_mode()
    def read(self, question, source, *, mode="runs", erase=False):
        """Return a physical answer. A detected page wider than the model is rejected."""
        obs = self.observe(question, source, controls=mode != "runs")
        return obs.answer(self.attention, mode, erase=erase)
