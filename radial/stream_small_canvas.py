"""Fill arbitrary holes in a page with physical ink before any character recognition."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from . import stream_page_fill as page
from .stream_folio import Folio
from .stream_glance import Field, PRETRAIN, AREA, STRIDE
from .stream_selection_base import ROOT, asset
from .stream_thumbnail import Thumbnail
from .stream_visual_encoder import Configuration, Paint, Names, pick, TURN, MASK, PAD, GLYPH

ROOT_DOC = Path("evidence/stream-v1/page-encoder/glance")
TERMINALS = {
    "shift": "77b04d81d43caecea0eedb7244c4bce177c816e0fa59e9e36536e2ba550e4406",
    "wide": "4ef0a57821d2b95445bdaf6ec0e992557ff482015d31dc98dbe826f0585668a5",
    "fixed": "d83d4a2a36beafc4e80e07450c5478fa8fde4f6ae4f9e9736e91a60213fb1898",
}


class Local(nn.Module):
    """Same trained projection as the page learner, without any distillation path."""

    def __init__(self, arm):
        super().__init__()
        self.field = Field(arm)
        self.link = nn.Sequential(
            nn.Linear(self.field.shape.output, 256), nn.GELU(), nn.Linear(256, 256), nn.LayerNorm(256)
        )

    def forward(self, x, role, sites):
        return self.link(pick(self.field(x, role), sites))


PARTS = {
    "canvas": "e439dc35a41dfa5624ad826f898b19a81183360107cce65ab0b789837e8315d2",
    "names": "db0c064621b9a7f8c6304d63bbfbe84bab71cab7b14c4883bc2575cb321389ba",
}
FOLDER = Path(".local/stream-v1/page-encoder/glance/restoration/projected/")


def components(*, device="cpu", root=ROOT, read=False):
    """Image-only use never instantiates the spelling head or teacher."""
    name = "names" if read else "canvas"
    part = Names() if read else Paint(Configuration())
    path = asset(Path(root).resolve(), FOLDER / (name + ".safetensors"), PARTS[name])
    part.load_state_dict(load_file(str(path)), strict=True)
    return part.eval().requires_grad_(False).to(device)


def interpreter(device="cpu", *, root=ROOT):
    return page.Interpreter(components(read=True, device=device, root=root), PARTS["names"])


def observe(page, holes, sensor):
    """Collect *only* anonymous visible pictures. Erase before conversion and pooling."""
    bank = {}
    positions = []
    for i, cell in enumerate(page.cells):
        if i not in holes:
            positions.append((i, bank.setdefault(cell.anonymous(), len(bank))))
    image = torch.zeros((len(page) + 2, AREA))
    if positions:
        rows = torch.from_numpy(sensor(tuple(bank))).float().div_(255).half().float()
        slots, indices = zip(*positions, strict=True)
        image[[i + 1 for i in slots]] = rows[list(indices)]
    roles = torch.full((len(page) + 2,), GLYPH, dtype=torch.long)
    roles[[0, -1]] = TURN
    if holes:
        roles[[i + 1 for i in holes]] = MASK
    return image, roles


class Restorer:
    """Reconstruct a missing part of a glyph stream. No script inventory required."""

    def __init__(self, net, canvas, sensor, *, weights=None):
        if net.training or canvas.training:
            raise ValueError("Expected frozen layers")
        self.net, self.canvas, self.sensor = net, canvas, sensor
        self.device = next(net.parameters()).device
        self.weights = weights

    @classmethod
    def load(cls, arm="shift", *, root=ROOT, device="cpu", compiled=None):
        root = Path(root).resolve()
        if arm not in PRETRAIN:
            raise ValueError("Unknown painter")
        info = json.loads(asset(root, ROOT_DOC / f"paint-{arm}.json", TERMINALS[arm]).read_bytes())
        net = Local(arm)
        if not (
            info["stage"] == "paint"
            and info["arm"] == arm
            and info["total"] == info["steps"] == 16384
            and info["parameters"] == sum(p.numel() for p in net.parameters())
        ):
            raise ValueError("Incomplete visual learning")
        preferred = FOLDER / f"{arm}.safetensors"
        path = asset(root, preferred if (root / preferred).is_file() else info["file"], info["weights"])
        net.load_state_dict(load_file(str(path)), strict=True)
        return cls(
            net.eval().requires_grad_(False).to(device),
            components(root=root, device=device),
            Thumbnail(compiled=compiled),
            weights=dict(field=info["weights"], canvas=PARTS["canvas"]),
        )

    @torch.inference_mode()
    def render(self, source, holes, *, sites=None):
        if not isinstance(source, Folio) or not 1 <= len(source) <= page.MAXIMUM:
            raise ValueError("Pass 1–4096 original cells")
        n = len(source)
        holes = page.validate(holes, n)
        order = holes if sites is None else page.validate(sites, n)
        if not order:
            raise ValueError("Select at least one output")
        image, role = (x.to(self.device) for x in observe(source, set(holes), self.sensor))
        stamps = torch.empty((len(order), AREA), device=self.device, dtype=torch.uint8)
        done = 0
        for left, right, start, stop in page.spans(n):
            dest = [j for j, t in enumerate(order) if left <= t < right]
            if not dest:
                continue
            pad = (start - stop) % STRIDE
            ink = F.pad(image[start:stop], (0, 0, 0, pad))
            state = F.pad(role[start:stop], (0, pad), value=PAD)
            query = torch.tensor([[order[j] + 1 - start for j in dest]], device=self.device)
            marks = self.canvas(self.net(ink[None], state[None], query))[0]
            if not torch.isfinite(marks).all():
                raise ArithmeticError("Nonfinite stamp")
            stamps[dest] = (marks * 255).round().byte()
            done += len(dest)
        if done != len(order):
            raise ArithmeticError("Incomplete drawing")
        raw = page.pack(stamps[None])
        if not torch.equal(page.read_sheet(raw).flatten(1), stamps.cpu()):
            raise ArithmeticError("Physical output differs from prediction")
        return page.Drawing(raw, order, n)
