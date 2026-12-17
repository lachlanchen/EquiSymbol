"""Reusable page evidence with visual marks outside a fixed alphabet.

The optical normalization belongs to the page. Every question gets a new
comparison to the observed shapes, including exact matches of unknown
marks. Changes create new layers, never a new camera measurement.
"""

from __future__ import annotations
from copy import copy
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image
import torch

from radial.stream_folio import Folio, Glyph
from . import phrases, page_flow as flow, open_page as cache, reading_session as session
from .context_reader import optical
from .drawing_stream import insertions
from .field_system import _quotation
from .illustrated_reader import Illustrated
from .phrase_system import Observed, LIMIT
from .point_page import reduce_keys
from .visual_cache import identity
from .visual_features import MIN_POSTERIOR
from .visual_roles import Reader as Adapted


@dataclass(frozen=True)
class Features:
    lookup: object
    vectors: torch.Tensor
    ranks: np.ndarray
    positions: np.ndarray
    additions: tuple


def _measure(r, states, gaps, fits):
    """Keep a linear-size description of all ordinary marks, without prompts."""
    if not fits:
        dummy = torch.zeros(1, dtype=torch.long, device=r.device)
        return r._moments(states, gaps, dummy, dummy.bool(), False)[0][:3], None
    keys = r.eye.key(states).to(r.keys.dtype).contiguous()
    args = r.scale, r.space.slots, gaps, MIN_POSTERIOR
    if r.device.type == "cuda":
        with torch.cuda.device(r.device):
            summary, state = cache._measure_cuda(keys, r.keys, r.values, *args)
        state = replace(state, mean=r.embeddings.index_select(0, summary[0].long()))
    else:
        summary, norm = reduce_keys(keys, r.keys, *args)
        state = cache._State(keys, gaps, norm, r.embeddings.index_select(0, summary[0].long()))
    return summary.cpu().numpy(), state


def _correspondence(r, state, query, keep):
    if r.device.type == "cuda":
        with torch.cuda.device(r.device):
            out = cache._look_cuda(state, r.keys, r.scale, query, keep)
    else:
        single, yes, indexes = session._classes(query, keep)
        out = cache._look(state, r.keys, r.scale, single, yes).index_select(0, indexes)
    return out.cpu().numpy()


def _mix(r, image, plane, rows, marks):
    try:
        boxes, gaps, states = r._located(plane) if plane is not None else r._centers(image)
    except ValueError as err:
        if str(err) != "No detected centers" or not marks:
            raise
        boxes = np.empty((0, 4), np.int32)
        gaps = np.empty(0, bool)
        states = None
    ix = insertions(rows, boxes, marks)
    n = len(ix.regions)
    visible = np.flatnonzero(ix.ordinary >= 0)
    fits = n < LIMIT
    choices = np.full(n, -1, dtype=np.int32)
    confidence = np.empty(n, dtype=np.float32)
    state = None
    if len(visible):
        ids = ix.ordinary[visible]
        vectors = states.index_select(0, torch.as_tensor(ids, dtype=torch.long, device=r.device))
        active = torch.as_tensor(gaps[ids], device=r.device)
        values, state = _measure(r, vectors, active, fits)
        choices[visible] = values[1]
        confidence[visible] = np.where(gaps[ids], 1.0, values[2])
    for j in ix.additions:
        confidence[j] = marks[-1 - ix.ordinary[j]].score
    if not np.isfinite(confidence).all():
        raise ArithmeticError("Invalid confidence")
    for a in ix.regions, choices, confidence:
        a.setflags(write=False)
    args = image, ix.regions, choices, confidence, r.register
    raw = flow.Field(*args) if plane is None else flow.GrayField(*args, plane)
    layer = session.Layer(raw)
    if not fits:
        return phrases.View(layer), tuple(map(int, ix.additions))
    all_vectors = r.embeddings.new_empty((n, r.embeddings.shape[-1]))
    ranks = np.zeros(n, dtype=np.uint16)
    if state is not None:
        all_vectors[torch.as_tensor(visible, device=r.device)] = state.mean
        ranks[visible] = r.rank[choices[visible]]
    pictures = [Glyph.from_image(image.crop(ix.regions[j].tolist())) for j in ix.additions]
    x = optical(r.language.writer.writer.camera, pictures)
    all_vectors[torch.as_tensor(ix.additions, device=r.device)] = x.to(all_vectors)
    additions = tuple((int(j), identity(pic)) for j, pic in zip(ix.additions, pictures, strict=True))
    return phrases.View(layer, Features(state, all_vectors, ranks, visible, additions)), tuple(
        map(int, ix.additions)
    )


@dataclass(frozen=True)
class Reading(phrases.Page):
    execution: object
    drawings: tuple[int, ...] = ()

    @torch.inference_mode()
    def observe(self, question):
        r = self.model
        if self.camera == "marks":
            return super().observe(question)
        q = r.model.prepare(question).working.visual
        if not 1 <= len(q) < LIMIT:
            raise ValueError("Use a nonempty question fitting within the reading window")
        surface = self.native.field
        if len(q) + len(self) > LIMIT:
            return Observed(surface, q, None, None, None, None)
        visual = self.native.optical
        if not isinstance(visual, Features):
            return super().observe(q)
        labels, query, keep, head = r._question(q)
        match = np.zeros((len(q), len(self)), dtype=np.float32)
        if visual.lookup is not None:
            match[:, visual.positions] = _correspondence(r, visual.lookup, query, keep)
        known = [identity(g) for g in q.cells]
        # The optical reader uses -1 for *no* match. Local image identities
        # let two unseen shapes agree without entering the global vocabulary.
        if np.any(labels < 0):
            local = {}
            start = int(labels.max()) + 1
            labels = np.asarray(
                [
                    value if value >= 0 else local.setdefault(key, start + len(local))
                    for value, key in zip(labels, known, strict=True)
                ],
                dtype=np.int32,
            )
        for j, picture in visual.additions:
            match[:, j] = [k == picture for k in known]
        keys = np.concatenate((np.fromiter(map(r._key, q.cells), dtype=np.uint16), visual.ranks))
        optics = visual.vectors
        if not surface.changes:
            layout = flow.run_probabilities(labels, match)
        else:
            optics, layout = session._intervene(match, optics, q, surface.changes, r)
            for i, g in surface.changes:
                keys[len(q) + i] = r._key(g)
        return Observed(surface, q, head, optics, layout, keys)

    @torch.inference_mode()
    def ask(self, question):
        return _quotation(self.observe(question).answer(self.execution))


class Surface:
    """Share one reader and its automatic boundary detector across open pages."""

    def __init__(self, reader: Illustrated):
        self.reader = reader
        self.base = copy(reader.base)
        self.attention = reader.attention
        self.entries = reader.entries
        if isinstance(self.attention, Adapted):
            # Long articles still use the original window model.
            self.base.attention = self.attention.core

    @classmethod
    def load(cls, manifest, pin, *, device="cpu"):
        return cls(Illustrated.load(manifest, pin, device=device))

    def inventory(self):
        result = self.base.inventory()
        extra = {"detector": self.reader.detector}
        if isinstance(self.attention, Adapted):
            adapted = self.attention.overlay.net
            if adapted.reader is not self.base.attention.net:
                raise ValueError("Expected one shared reader")
            extra["role"] = adapted.update
        for name, net in extra.items():
            params = list(net.parameters())
            if net.training or any(p.requires_grad or p.device != self.base.device for p in params):
                raise ValueError("Invalid extension")
            n = sum(p.numel() for p in params)
            result["groups"][name] = n
            result["parameter_bytes"] += sum(p.numel() * p.element_size() for p in params)
            for key in ("parameters", "total", "floating"):
                result[key] += n
        if result["total"] != self.entries:
            raise ValueError("The inventory differs from the release")
        return result

    def __getattr__(self, name):
        return getattr(self.base, name)

    @torch.inference_mode()
    def open(self, source):
        photo = isinstance(source, Image.Image) or (
            isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
        )
        raw = session._frame_or_image(source) if photo else source
        if photo and not isinstance(raw, Folio):
            image, plane, rows, marks = self.reader.proposals(raw)
            if marks:
                view, index = _mix(self.base, image, plane, rows, marks)
                return Reading(self.base, "lines", None, view, self.attention, index)
        page = self.base.open(raw)
        return Reading(self.base, page.camera, page.logit, page.native, self.attention)

    def observe(self, question, source):
        return self.open(source).observe(question)

    def read(self, question, source, *, erase=False):
        return self.observe(question, source).answer(self.attention, erase=erase)
