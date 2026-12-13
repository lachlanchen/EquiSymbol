"""Intrinsic decisions at visual addresses, including empty and repeated answers."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load

from .stream_match_router import fields, mix, statement
from .stream_neighbor import basis
from .stream_visual_match import features, OLD

LOCAL = 12 + 1 + 2 * 5
LEARNED = ("local", "contextual")
FIXED = ("original", "handwriting", "mean", "router", "spatial", "empty")
SCORED = FIXED[:-1] + LEARNED
MEASURES = FIXED + LEARNED + ("one",)


def spatial(planes):
    """Two normalized ink crops and two unsigned edge projections. One record per sign."""
    if planes.ndim != 4 or planes.shape[1:] != (2, 48, 48) or planes.dtype != torch.uint8:
        raise ValueError("Expected paired 48 pixel planes")
    x = planes.float() / 255
    h = F.pad(x[:, 1:2], (1, 1, 1, 1))
    dy = h[:, :, 2:, 1:-1] - h[:, :, :-2, 1:-1]
    dx = h[:, :, 1:-1, 2:] - h[:, :, 1:-1, :-2]
    u = F.avg_pool2d(torch.cat((x, dx.abs(), dy.abs()), dim=1), 4)
    u = u.flatten(2)
    return F.normalize(u - u.mean(-1, keepdim=True), dim=-1)


def translate(q, k):
    """Cosines at center and best local match per plane, with no wrap or location prior."""
    b, m, c, _ = q.shape
    edges = F.pad(q.reshape(b, m, c, 12, 12), (1, 1, 1, 1))
    shifts = edges.unfold(3, 12, 1).unfold(4, 12, 1).reshape(b, m, c, 9, 144)
    # A shift partly outside the observed field loses the missing support.
    dots = shifts.transpose(1, 2).reshape(b, c, m * 9, 144) @ k.permute(0, 2, 3, 1)
    scores = dots.reshape(b, c, m, 9, -1).permute(0, 2, 4, 1, 3)
    center = scores[..., 4]
    peak = scores.amax(-1)
    return torch.cat((center, center.mean(-1, keepdim=True), peak, peak.mean(-1, keepdim=True)), dim=-1)


def local(q, k, eq, qi, ki):
    x = features(q, k, eq, True)
    first = F.normalize(q[..., :OLD], dim=-1) @ F.normalize(k[..., :OLD], dim=-1).transpose(1, 2)
    return torch.cat((x, first.unsqueeze(-1), translate(qi, ki)), dim=-1)


def context(x, live):
    """Each candidate sees population statistics and a strongest *other* per coordinate."""
    m = live.unsqueeze(-1)
    count = m.sum(-2, keepdim=True).clamp_min(1)
    mean = x.masked_fill(~m, 0).sum(-2, keepdim=True) / count
    u = x - mean
    dev = (u.square().masked_fill(~m, 0).sum(-2, keepdim=True) / count + 0.0004).sqrt()
    padded = F.pad(x.masked_fill(~m, -4), (0, 0, 0, 1), value=-4)
    a, b = padded.topk(2, dim=-2).values.unbind(-2)
    other = torch.where(x == a.unsqueeze(-2), b.unsqueeze(-2), a.unsqueeze(-2))
    other = other.masked_fill(other < -3, 0)
    return torch.cat((x, u, (u / dev).clamp(-10, 10), dev.expand_as(x), x - other), -1)


class Matcher(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in LEARNED:
            raise ValueError("Unknown learned arm")
        self.kind = kind
        w = LOCAL if kind == "local" else 5 * LOCAL
        self.net = nn.Sequential(
            nn.Linear(w, 80),
            nn.SiLU(),
            nn.Linear(80, 64),
            nn.SiLU(),
            nn.Linear(64, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, x, live):
        return self.net(x if self.kind == "local" else context(x, live)).squeeze(-1)

    @classmethod
    def load(cls, kind, path, digest, device="cpu"):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Wrong search weights")
        model = cls(kind)
        model.load_state_dict(load(raw))
        return model.eval().requires_grad_(False).to(device)


def objective(scores, live, target):
    """Logistic set scoring plus a competing null. No sampling within a leaf."""
    hits = target & live
    bce = F.binary_cross_entropy_with_logits(scores, hits.float(), reduction="none")
    lset = bce.masked_fill(~live, 0).sum(-1)
    y = F.pad(hits.float(), (0, 1))
    y[..., -1] = ~hits.any(-1)
    z = F.pad(scores.masked_fill(~live, -1e9), (0, 1))
    rival = z.logsumexp(-1) - (y * z).sum(-1) / y.sum(-1)
    return torch.stack((lset.mean(), rival.mean()))


def compare(q, k, eq, qi, ki, models, gate):
    """All positions valid. Positions and query counts can vary from one leaf to another."""
    x = local(q, k, eq, qi, ki)
    live = torch.ones_like(eq)
    p, r = fields(q, k, live)
    scores = {
        "original": x[..., 12],
        "handwriting": x[..., 8],
        "mean": (x[..., 12] + x[..., 8]) / 2,
        "router": mix(p, r, gate(statement(q, p, r)))[..., :-1],
        "spatial": x[..., -1],
    }
    scores.update({kind: layer(x, live) for kind, layer in models.items()})
    return scores


def through_field(scores):
    """Encode the simultaneous replies as a superposition in a balanced position field."""
    if scores.dtype != torch.float32 or not torch.isfinite(scores).all():
        raise ValueError("Expected finite single precision scores")
    u = scores.double()
    h = basis(u.shape[-1], u).sign()
    # Block float exponents so both Walsh sums are exact in binary64 even
    # for subnormal inputs. 24 + 6 + 2*11 significant bits suffice.
    band = torch.div(torch.frexp(u)[1], 7, rounding_mode="floor")
    bands = torch.unique(band)
    encoded = [u.masked_fill(band != i, 0) @ h for i in bands]
    recovered = sum((v @ h.T) / h.shape[1] for v in encoded).float()
    if not torch.equal(scores, recovered):
        raise ArithmeticError("Address readback differs")
    return recovered
