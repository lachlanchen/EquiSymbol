"""A probability mixture over earlier drawings and the option to look nowhere."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load

from .stream_mix_decode import Prompt
from .stream_visual_match import CHANNELS, OLD, NEW, SENSOR, VisualMemory

# Per matcher: null, highest probability, top two gap, entropy. Also total variation.
SUMMARIES = 9
INPUTS = CHANNELS + SUMMARIES
MODES = ("equal", "router")


def cosine(q, k, allowed):
    """The same distribution as Occurrences.cues before its five taps."""
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError("Incompatible visual shapes")
    if allowed.dtype != torch.bool or allowed.shape != (*q.shape[:2], k.shape[1]):
        raise ValueError("Expected an explicit permission for every pair")
    valid = allowed & q.ne(0).any(-1)[:, :, None] & k.ne(0).any(-1)[:, None, :]
    with torch.autocast(q.device.type, enabled=False):
        dots = F.normalize(q.float(), dim=-1) @ F.normalize(k.float(), dim=-1).transpose(1, 2)
        return F.pad((28 * (dots - 0.38)).masked_fill(~valid, -torch.inf), (0, 1)).softmax(-1)


def fields(q, k, allowed):
    if q.size(-1) != CHANNELS or k.size(-1) != CHANNELS or not k.size(1):
        raise ValueError("Expected a stroke and a handwriting view per drawing")
    p = cosine(q[..., :OLD], k[..., :OLD], allowed)
    r = cosine(q[..., OLD : OLD + NEW], k[..., OLD : OLD + NEW], allowed)
    return p, r


def statement(q, p, r):
    """Query and summaries only, invariant to permuting the permitted key addresses."""

    def summarize(x):
        high, next_best = x.topk(2, dim=-1).values.unbind(-1)
        entropy = -(x * x.clamp_min(1e-30).log()).sum(-1)
        return x[..., -1], high, high - next_best, entropy

    with torch.autocast(q.device.type, enabled=False):
        norm = F.normalize
        views = q.float()
        a = norm(views[..., :OLD], dim=-1)
        b = norm(views[..., OLD : OLD + NEW], dim=-1)
        logits = views[..., OLD + NEW :]
        style = logits.softmax(-1).masked_fill(~logits.ne(0).any(-1, keepdim=True), 0.0)
        summary = torch.stack((*summarize(p), *summarize(r), 0.5 * (p - r).abs().sum(-1)), -1)
        return torch.cat((a, b, style, summary), -1)


def mix(p, r, weight):
    if p.shape != r.shape or weight.shape != p.shape[:-1]:
        raise ValueError("One mixture weight for each query")
    return (1 - weight[..., None]) * p + weight[..., None] * r


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(INPUTS, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return 0.01 + 0.98 * self.layers(x.float()).squeeze(-1).sigmoid()

    @classmethod
    def load(cls, path, pin, device="cpu"):
        b = Path(path).read_bytes()
        if not pin or sha256(b).hexdigest() != pin:
            raise ValueError("Missing or damaged router")
        m = cls()
        m.load_state_dict(load(b), strict=True)
        if not all(torch.isfinite(x).all() for x in m.parameters()):
            raise ValueError("Invalid gate weights")
        return m.to(device).eval().requires_grad_(False)


@dataclass
class Routed(VisualMemory):
    # Original appearance embedding and image readout stay untouched.
    compare: Router | None

    def components(self):
        if self.coordinates is None or self.coordinates.shape != (*self.features.shape[:2], SENSOR):
            raise ValueError("Missing handwriting observations")
        views = torch.cat((self.features, self.coordinates), -1)
        z = views.gather(1, self.objects[:, :, None].expand(-1, -1, CHANNELS))
        earlier = self.index[:, None, :] < self.index[:, :, None]
        allowed = self.present[:, None, :] & self.present[:, :, None] & earlier
        p, r = fields(z, z, allowed)
        w = torch.full_like(p[..., 0], 0.5) if self.compare is None else self.compare(statement(z, p, r))
        return p, r, w

    def retrieval(self):
        return mix(*self.components())


def prompt(records, device, ordinary, hand, gate):
    if ordinary.ndim != 2 or ordinary.size(-1) != OLD or hand.shape != (len(ordinary), SENSOR):
        raise ValueError("Two views required for every input")
    p = Prompt.from_bound(records, device, torch.cat((ordinary, hand), dim=-1))
    occ = p.occurrences
    v, t = occ.features.split((OLD, SENSOR), -1)
    memory = Routed(occ.index, occ.present, occ.objects, v.contiguous(), t.contiguous(), gate)
    return Prompt(p.tokens, p.lengths, memory)
