"""Visual answer intervals from anonymous input ink, with no learned alphabet."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, NamedTuple
from hashlib import sha256
import numpy as np
import torch
from safetensors.torch import load_file

from .quote_visual_page import Selection
from .stream_attention_transfer import SIDE, positions
from .stream_folio import Folio
from .stream_glance import AREA, ARMS, Selector
from .stream_image_pointer import Page
from .stream_passage_pointer import table, decisions
from .stream_selection_base import ROOT, asset
from .stream_thumbnail import Thumbnail
from .stream_unlabelled_reader import Input, ink_output

FOLDER = Path("evidence/stream-v1/page-encoder/glance")


class Memory(NamedTuple):
    """A read-only set of thumbnails and their exact visible keys, without fitted answers."""

    rows: Mapping
    size: int


def key(g):
    return g.width, g.height, g.rgba


def restore(arm, pin, *, root=ROOT, device="cpu", weights=None):
    if arm not in ARMS:
        raise ValueError("Unknown reader")
    root = Path(root).resolve()
    report = json.loads(asset(root, FOLDER / f"find-{arm}.json", pin).read_bytes())
    net = Selector(arm)
    if (
        report["arm"] != arm
        or report["stage"] != "find"
        or report["steps"] != report["total"]
        or report["steps"] != 13575
        or report["parameters"] != net.dimensions()["total"]
    ):
        raise ValueError("Wrong model or stage")
    path = asset(root, report["file"] if weights is None else weights, report["weights"])
    net.load_state_dict(load_file(str(path)), strict=True)
    return net.eval().requires_grad_(False).to(device)


class Reader:
    """Input, network, and protected readout have distinct interfaces."""

    def __init__(self, net, *, compiled=None, fit=None):
        if net.training or net.arm not in ARMS or any(p.requires_grad for p in net.parameters()):
            raise ValueError("Use frozen weights")
        self.layer = net
        self.device = next(net.parameters()).device
        self.arm = net.arm
        self.sensor = Thumbnail(compiled=compiled)
        self.fit = fit

    @classmethod
    def load(cls, arm, fit, *, root=ROOT, device="cpu", weights=None, compiled=None):
        return cls(
            restore(arm, fit, root=root, device=device, weights=weights), fit=fit, compiled=compiled
        )

    def page(self, source):
        """For a second question. A different rectangle forces a new measurement."""
        if not isinstance(source, Folio) or not 0 < len(source) <= 959:
            raise ValueError("Require a source with room for at least one question cell")
        unique = {key(g): g for g in source.cells}
        values = self.sensor(unique.values())
        values.setflags(write=False)
        return Memory(
            MappingProxyType(dict(zip(unique, values, strict=True))),
            values.nbytes + sum(len(k[2]) for k in unique),
        )

    def planes(self, cells, memory=None):
        if memory is None:
            return self.sensor(cells)
        rows = np.empty((len(cells), AREA), dtype="u1")
        rest = []
        for i, g in enumerate(cells):
            thumb = memory.rows.get(key(g))
            if thumb is None:
                rest.append(i)
            else:
                rows[i] = thumb
        if rest:
            rows[rest] = self.sensor([cells[i] for i in rest])
        return rows

    @torch.inference_mode()
    def observe(self, pairs, memory=None):
        if not 1 <= len(pairs) <= 32:
            raise ValueError("Use 1 to 32 questions")
        cells, index, sizes = table(pairs)
        n = max(len(a) + len(b) for a, b in pairs)
        ids = np.zeros((len(pairs), n), np.int32)
        layout = np.zeros((len(pairs), n, SIDE), np.uint8)
        p = 0
        for i, (question, passage) in enumerate(pairs):
            size = len(question) + len(passage)
            values = index[p : p + size]
            ids[i, :size] = values
            layout[i, :size] = positions(values, len(question))
            p += size
        assert p == len(index)
        thumbs = self.planes(cells, memory)
        table8 = np.zeros((1 + len(cells), AREA), np.uint8)
        table8[1:] = thumbs

        def tensor(x):
            return torch.as_tensor(x, device=self.device)

        bank = tensor(table8).float().div_(255).half().float()
        return Input(Page(tensor(ids), tensor(layout), None, tensor(sizes).reshape(-1, 2)), bank)

    @torch.inference_mode()
    def choose(self, pairs, view, *, record=None):
        if view.page.sizes.tolist() != [[len(q), len(p)] for q, p in pairs]:
            raise ValueError("Misaligned questions and pages")
        scores = self.layer(view.page, view.bank)
        if record is not None:
            record(view, scores)
        routes = decisions(scores, view.page)
        return [ink_output(passage, route) for (_, passage), route in zip(pairs, routes, strict=True)]

    def predict(self, pairs, memory=None, *, record=None):
        return self.choose(pairs, self.observe(pairs, memory), record=record)

    def select(self, question, source, memory=None):
        # The measurement code keys by width, height and RGBA only.
        # The readout drops any provenance tags. The model never sees them.
        out = self.predict([(question, source)], memory)[0]
        answer = Selection(out.visual, out.edges, out.left, out.probability, out.runner_up)
        if answer.pictures != source.take(range(answer.start, answer.stop)).strip_labels():
            raise ArithmeticError("Address and displayed pixels disagree")
        return answer


def measurements_digest(observation):
    """Stable commitment across devices for a batched input."""
    h = sha256(b"unlabelled-thumbnail-v1")
    for t in (
        observation.page.source,
        observation.page.layout,
        observation.page.sizes,
        observation.bank,
    ):
        h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
