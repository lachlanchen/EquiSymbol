"""Return an unnamed glyph by its role in surrounding print, keeping the original pixels."""

from __future__ import annotations
from dataclasses import dataclass
from math import floor
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load
from radial.stream_folio import Folio
from . import ink_slots as slot, visual_quote as v, prompt, network


def sampling(size, grid, centers):
    """Equal shares for local interpolation and a clipped 3 by 3 neighbourhood.

    Integer page coordinates address pixel centres. A cell spans the same
    fraction of the page that it spans of the merged grid. At boundaries,
    interpolation is constant beyond the first/last cell centre.
    """
    w, h = size
    rows, cols = grid
    if min(w, h, rows, cols) < 1:
        raise ValueError("Empty grid")
    mat = np.zeros((len(centers), rows, cols), dtype=np.float64)
    for n, (x, y) in enumerate(centers):
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Pixel lies outside the page")
        a = max(0, min(rows - 1, (y + 0.5) * rows / h - 0.5))
        b = max(0, min(cols - 1, (x + 0.5) * cols / w - 0.5))
        r, c = floor(a), floor(b)
        for i, wi in ((r, 1 - a + r), (min(r + 1, rows - 1), a - r)):
            for j, wj in ((c, 1 - b + c), (min(c + 1, cols - 1), b - c)):
                mat[n, i, j] += 0.5 * wi * wj
        u, z = floor(a + 0.5), floor(b + 0.5)
        local = mat[n, max(u - 1, 0) : u + 2, max(z - 1, 0) : z + 2]
        local += 0.5 / local.size
    return torch.from_numpy(mat.reshape(len(centers), rows * cols).astype("float32"))


@dataclass(frozen=True)
class Sheet:
    plane: prompt.Plane
    weights: torch.Tensor

    @classmethod
    def prepare(cls, proc, page, centers):
        if not centers:
            raise ValueError("Missing proposals")
        view = prompt.Plane.prepare(proc, page.convert("RGB"), prompt.PAGE)
        grid = v.grid(view.grid)
        return cls(view, sampling(page.size, grid, centers))

    @torch.inference_mode()
    def features(self, proc, trunk, question):
        """One complete, unpadded request. Questions cannot share one another's states."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A typed question is required")
        text = prompt.roles(question, True, False)
        ids = prompt.script(proc.tokenizer, text, [self.plane.length])
        req = prompt.Prompt(tuple(ids), (self.plane,))
        inputs, lens, _ = prompt.batch(trunk, [req], device=trunk.device)
        if lens != [len(ids)]:
            raise ValueError("Unexpected padding")
        q, values, _ = v.gather(network.encode(trunk, inputs), [req])
        keys = self.weights.to(trunk.device) @ values[0]
        return q.float(), keys[None], len(ids)


def restore(path, expected, device):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Different projection")
    head = v.Head()
    state = load(raw)
    if any(t.dtype != torch.float32 or not t.isfinite().all() for t in state.values()):
        raise ValueError("Invalid projection")
    head.load_state_dict(state, strict=True)
    return head.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def choose(head, q, k):
    if q.shape[:2] != (1, 1) or len(k) != 1 or not k.shape[1]:
        raise ValueError("Use exactly one request with at least one candidate")
    valid = torch.ones(k.shape[:2], device=q.device, dtype=torch.bool)
    logits = head(q, k, valid)[0, 0].double().cpu()
    if not logits.isfinite().all():
        raise ArithmeticError("Non-finite selection")
    return int(logits.argmax().item()), logits.tolist()


@dataclass(frozen=True)
class Quotation:
    """Available glyphs, selected glyph and local scores in reading order."""

    slots: tuple[slot.Slot, ...]
    available: Folio
    pick: int | None
    log_probability: tuple[float, ...]

    @property
    def answer(self):
        return (
            Folio(())
            if self.pick is None
            else Folio((self.available.cells[self.pick],))
        )


class Reader:
    """Attach the line detector and contextual projection to an open visual reader."""

    def __init__(self, model, detector, head):
        self.model = model
        self.detector = detector
        self.head = head

    @torch.inference_mode()
    def read(self, image: Image.Image, question: str):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A typed question is required")
        with self.model.lock:
            slots = slot.locate(self.detector, image)
            if not slots:
                return Quotation((), Folio(()), None, ())
            paper, centers = slot.frame(image, slots)
            page = Sheet.prepare(self.model.proc, paper, centers)
            q, k, _ = page.features(self.model.proc, self.model.trunk, question)
            i, logs = choose(self.head, q, k)
            return Quotation(slots, slot.glyphs(image, slots), i, tuple(logs))
