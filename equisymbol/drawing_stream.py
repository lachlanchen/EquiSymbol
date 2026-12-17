"""One visual stream of ordinary print and untranscribed source images.

A drawing is an ordinary optical observation with no glossary entry. Its role
is chosen by the same reader that decides which printed letters to quote.
"""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import torch

from radial.stream_folio import PIXELS, Glyph
from . import page_flow as flow
from .context_reader import optical
from .phrase_system import Observed
from .visual_boundaries import detect, MODES
from .visual_cache import identity


@dataclass(frozen=True)
class Index:
    regions: np.ndarray
    ordinary: np.ndarray
    additions: np.ndarray


def insertions(rows, boxes, drawings):
    """Preserve surviving characters, removing interior duplicate detections."""
    if len(boxes) > flow.MAX_OUTPUT or len(drawings) > flow.MAX_OUTPUT:
        raise ValueError("Too many addresses")
    mid = (rows[:-1, 3].astype("i8") + rows[1:, 1]) // 2
    line = np.searchsorted(mid, (boxes[:, 1] + boxes[:, 3]) // 2, side="right")
    taken = np.zeros(len(boxes), bool)
    extra = []
    for i, prop in enumerate(drawings):
        left, y, right, t = prop.rect
        r = int(np.searchsorted(mid, (y + t) // 2, side="right"))
        width = boxes[:, 2] - boxes[:, 0]
        center = boxes[:, 2] + boxes[:, 0]
        overlap = np.minimum(boxes[:, 2], right) - np.maximum(boxes[:, 0], left)
        inside = ((center >= 2 * left) & (center < 2 * right)) | (2 * overlap > width)
        taken |= (line == r) & inside
        extra.append([r, left + right, -1 - i])
    keep = np.flatnonzero(~taken)
    # Keep ordinary ties in camera order. The line measurement supplies reading order.
    events = np.concatenate(
        [
            np.column_stack((line[keep], boxes[keep, 0] + boxes[keep, 2], keep)),
            np.array(extra, dtype=np.int64).reshape(-1, 3),
        ]
    )
    address = events[np.lexsort((events[:, 1], events[:, 0])), 2]
    if not 0 < len(address) <= flow.MAX_OUTPUT:
        raise ValueError("Invalid number of glyphs")
    added = np.flatnonzero(address < 0)
    rect = np.empty((len(address), 4), dtype=np.int32)
    rect[added] = np.asarray([d.rect for d in drawings], dtype=np.int32).reshape(-1, 4)[
        -1 - address[added]
    ]
    rect[address >= 0] = boxes[address[address >= 0]]
    sizes = rect[:, 2:].astype("i8") - rect[:, :2]
    if (sizes <= 0).any() or sizes.prod(1).sum() > 2 * PIXELS:
        raise ValueError("Invalid output area")
    return Index(rect, address, added)


class Reader:
    """Extend an existing stream reader without changing its text or direct entry paths."""

    def __init__(self, model, detector, level, mode="pooled"):
        if mode not in MODES:
            raise ValueError("Unknown cut decision")
        self.base = model
        self.detector = detector
        self.level = level
        self.mode = mode
        self.device = model.device
        self.attention = model.attention

    @torch.inference_mode()
    def proposals(self, source):
        image, plane, _ = flow.unpack(source)
        gray = plane if plane is not None else np.ascontiguousarray(image.convert("L"))
        page, _ = flow.bands(gray)
        marks = detect(self.detector, page.ink, page.boxes, self.level, self.mode)
        return image, plane, page.boxes, marks

    @torch.inference_mode()
    def observe(self, question, source):
        image, plane, rows, marks = self.proposals(source)
        if not marks:
            return self.base.observe(question, source)
        return self.overlay(question, image, plane, rows, marks)

    @torch.inference_mode()
    def overlay(self, question, image, plane, rows, marks):
        r = self.base
        q = r.model.prepare(question).working.visual
        if not 1 <= len(q) < flow.MAX_CELLS:
            raise ValueError("Question length")
        try:
            boxes, gaps, states = r._located(plane) if plane is not None else r._centers(image)
        except ValueError as err:
            if not marks or str(err) != "No detected centers":
                raise
            boxes = np.empty((0, 4), np.int32)
            gaps = np.empty(0, bool)
            states = None
        idx = insertions(rows, boxes, marks)
        n = len(idx.regions)
        fits = n + len(q) <= flow.MAX_CELLS
        labels, query, keep, head = r._question(q)
        visible = idx.ordinary >= 0
        selected = np.full(n, -1, dtype="i4")
        confidence = np.zeros(n, dtype="f4")
        if fits:
            relative = np.zeros((len(q), n), dtype="f4")
            optics = torch.empty((n, head.shape[1]), dtype=head.dtype, device=r.device)
        if visible.any():
            ids = idx.ordinary[visible]
            device_ids = torch.tensor(ids, device=r.device, dtype=torch.long)
            active = torch.as_tensor(gaps[ids], device=r.device)
            t, winners, _ = r._moments(states.index_select(0, device_ids), active, query, keep, fits)
            selected[visible] = t[1].astype("i4")
            confidence[visible] = np.where(gaps[ids], 1.0, t[2])
            if fits:
                relative[:, visible] = t[3:]
                loc = torch.as_tensor(np.flatnonzero(visible), device=r.device)
                optics[loc] = r.embeddings.index_select(0, winners).to(optics.dtype)
        for j in idx.additions:
            confidence[j] = marks[-1 - idx.ordinary[j]].score
        args = image, idx.regions, selected, confidence, r.register
        field = flow.Field(*args) if plane is None else flow.GrayField(*args, plane)
        if not fits:
            return Observed(field, q, None, None, None, None)
        pictures = [Glyph.from_image(image.crop(idx.regions[j].tolist())) for j in idx.additions]
        if pictures:
            data = optical(r.language.writer.writer.camera, pictures)
            loc = torch.as_tensor(idx.additions, dtype=torch.long, device=r.device)
            optics[loc] = data.to(device=r.device, dtype=optics.dtype)
            qord = [identity(g) for g in q.cells]
            for j, pic in zip(idx.additions, pictures, strict=True):
                key = identity(pic)
                relative[:, j] = [v == key for v in qord]
        local_keys = np.zeros(n, dtype=np.uint16)
        local_keys[visible] = r.rank[field.choices[visible]]
        question_keys = np.fromiter(map(r._key, q.cells), dtype=np.uint16, count=len(q))
        layout = flow.run_probabilities(labels, relative)
        return Observed(field, q, head, optics, layout, np.concatenate((question_keys, local_keys)))

    def read(self, question, source, *, erase=False):
        from .reading_session import _frame_or_image
        from radial.stream_folio import Folio
        from PIL import Image

        photo = isinstance(source, Image.Image) or (
            isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
        )
        if photo and not isinstance(_frame_or_image(source), Folio):
            return self.observe(question, source).answer(self.attention, erase=erase)
        return self.base.read(question, source, erase=erase)
