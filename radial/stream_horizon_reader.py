"""Read a whole printed passage. Both endpoints may be anywhere on the page."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from .stream_selection_base import ROOT, asset
from .stream_visual_quotation import blank_question
from .stream_glance import Selector, STRIDE, pack, ungroup
from .stream_glance_reader import Reader, FOLDER
from .stream_visual_encoder import TURN, GLYPH, pick
from .stream_folio import Folio, LIMIT
from .stream_scroll_reader import rotations, extended_view
from .stream_unlabelled_reader import Input
from .stream_horizon import Span, Search, solve

STUDY = FOLDER.parent / "extent-free"


@dataclass(frozen=True)
class Answer:
    visual: Folio
    packet: bytes
    search: Search

    @property
    def span(self):
        return self.search.winner.span


def draw(page, result):
    packet = result.winner.span.pack()
    address, errors = Span.receive(packet)
    if address != result.winner.span or any(errors):
        raise ArithmeticError("Address changed on the glyph channel")
    return Answer(address.extract(page), packet, result)


def beyond(net, view, q):
    """The original three turns, shifts, padding and layers on a longer physical row.

    One row at a time so padding is limited to the final incomplete group.
    There is no learned extension and no change to a checkpoint's rotary cache.
    """
    page, bank = view.page, view.bank
    size = page.source.size(1)
    t = ((size + 3 + STRIDE - 1) // STRIDE) * STRIDE
    device = bank.device
    at = torch.arange(t, device=device)[None]
    restored = torch.arange(size, device=device)[None]
    restored = restored + 1 + (restored >= q).long()
    mapping = (at - 1 - (at > q + 1).long()).clamp(0, size - 1)
    live = at <= size + 2
    turns = (at == 0) | (at == q + 1) | (at == size + 2)
    field = net.field
    zero = page.source == 0
    image = bank[page.source].masked_fill(zero[..., None], 0)
    pos = page.layout.float() / 255
    # The PAD embedding is discarded at every stage, including before the skip.
    role = torch.where(turns, TURN, GLYPH)
    seen = field.eye(pick(image, mapping))
    start = torch.where(turns[..., None], field.special(role).to(seen.dtype), seen)
    side = pick(pos, mapping).masked_fill(turns[..., None], 0)
    start = (start + net.early(side).to(start.dtype)).masked_fill(~live[..., None], 0)
    cells = start
    cfg = field.shape.configuration
    cs = rotations(cfg, t // STRIDE + 1, device)
    for i, offset in enumerate(field.shape.shifts):
        x, mask = pack(cells, live, offset)
        x = x + field.phase[i].to(x.dtype)
        for block in field.blocks:
            x = block(x, cs[:, :, : x.size(1)], mask[:, None, None, :])
        cells = ungroup(x, offset, t).masked_fill(~live[..., None], 0)
    grouped = field.norm(cells.reshape(1, t // STRIDE, -1))
    trunk = field.split(grouped).reshape(1, t, -1)
    context = F.pad(start, (0, 0, 1, 1)).unfold(1, 3, 1).transpose(2, 3).reshape(1, t, -1)
    values = field.output(trunk + field.detail(context)).masked_fill(~live[..., None], 0)
    h = pick(values, restored) + net.late(pos)
    return h


class Horizon:
    """The visual encoder may run on a GPU. The final head searches on CPU."""

    def __init__(self, reader):
        if not isinstance(reader.layer, Selector) or reader.arm != "shift" or reader.layer.training:
            raise ValueError("Use a frozen shifted selector")
        self.reader = reader
        self.head = reader.layer.length.detach().float().cpu().numpy().copy()
        self.head.setflags(write=False)

    @classmethod
    def load(cls, fit, *, root=ROOT, device="cpu", weights=None, compiled=None):
        root = Path(root).resolve()
        report = json.loads(asset(root, STUDY / "fit.json", fit).read_bytes())
        net = Selector("shift")
        if (
            report["arm"] != "conditional"
            or report["steps"] != report["total"]
            or report["total"] != 14830
            or report["parameters"] != net.dimensions()["total"]
        ):
            raise ValueError("Unexpected visual course")
        path = asset(root, report["file"] if weights is None else weights, report["weights"])
        net.load_state_dict(load_file(str(path)), strict=True)
        return cls(Reader(net.eval().requires_grad_(False).to(device), fit=fit, compiled=compiled))

    @torch.inference_mode()
    def measure(self, question, page, *, erased=False):
        if (
            not isinstance(question, Folio)
            or not isinstance(page, Folio)
            or not (1 <= len(question) <= 576 and 1 <= len(page) <= LIMIT)
        ):
            raise ValueError("Supply a question of at most 576 glyphs and a complete visual folio")
        q = len(question)
        view = extended_view(self.reader, question, page.cells)
        if erased:
            view = Input(blank_question(view.page), view.bank)
        model = self.reader.layer
        h = model.states(view.page, view.bank) if q + len(page) <= 960 else beyond(model, view, q)
        raw = model.ends(h)[0, q:].float().contiguous().cpu().numpy()
        if not np.isfinite(raw).all():
            raise ArithmeticError("Invalid endpoint activations")
        return raw

    def predict(self, question, page, *, erased=False, exhaust=False):
        features = self.measure(question, page, erased=erased)
        return draw(page, solve(features, self.head, exhaust=exhaust))
