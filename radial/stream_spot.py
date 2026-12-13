"""Select a contiguous sequence of pictured positions in a question or its subject.

No text, path, catalogue number or optical score is used by the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from math import sqrt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stream_folio import Folio, Glyph

LIMIT = 256
WIDTH = 96
D = 64
R = 16
INPUTS = ("ink", "code")
NORM = 64


def walsh():
    j = np.arange(64, dtype=np.int32)
    parity = np.array([x.bit_count() % 2 for x in range(64)], dtype=np.float32)
    return (1 - 2 * parity[np.bitwise_and.outer(j, j)]) / 8


W = walsh()


def ink(g: Glyph):
    return (255 - np.asarray(g.visual(32).convert("L"), dtype=np.uint8)).reshape(16, 2, 16, 2).sum(
        axis=(1, 3), dtype=np.int32
    ).reshape(-1).astype(np.float32) / 1020


def code(g: Glyph):
    idx = int(g.digest[:6], 16)
    return W[[(idx >> s) & 63 for s in (18, 12, 6, 0)]].reshape(-1).copy()


def features(glyphs, mode):
    lookup = {"ink": ink, "code": code}[mode]
    return torch.from_numpy(np.stack([lookup(g) for g in glyphs]))


class Local(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.conv = nn.Conv1d(D, D * 2, 3, padding=dilation, dilation=dilation, groups=8)
        self.out = nn.Linear(D, D)

    def forward(self, x, active):
        h = (self.norm(x) * active).transpose(1, 2)
        return x + self.out(F.glu(self.conv(h), dim=1).transpose(1, 2))


class Global(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)

    def forward(self, x, active):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, 4, D // 4).permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=active.transpose(1, 2)[:, None])
        return x + self.out(h.transpose(1, 2).reshape(b, n, D))


class Finder(nn.Module):
    def __init__(self):
        super().__init__()
        self.plane = nn.Linear(256, D, bias=False)
        self.centre = nn.LayerNorm(D)
        self.role = nn.Linear(6, D)
        self.layers = nn.ModuleList([Local(1), Local(2), Global(), Local(4), Local(8), Global()])
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, R * 2 + 2))
        self.length = nn.Parameter(torch.zeros(WIDTH))

    def forward(self, shape, qsize, total):
        """Row-major span scores. End indices are inclusive here."""
        n = shape.size(1)
        i = torch.arange(n, device=shape.device)
        on = i[None, :] < total[:, None]
        ask = i[None, :] < qsize[:, None]
        start = torch.where(ask, 0, qsize[:, None])
        stop = torch.where(ask, qsize[:, None], total[:, None])
        a = i[None, :] - start
        b = stop - 1 - i[None, :]
        poses = torch.stack((ask, ~ask, a == 0, b == 0, a / NORM, b / NORM), -1).float()
        x = self.centre(self.plane(shape)) + self.role(poses)
        for layer in self.layers:
            x = layer(x, on[:, :, None])
        score = self.head(x).float()
        left, right, u, v = score.split((R, R, 1, 1), dim=2)
        d = i[None, :] - i[:, None]
        valid = ((d >= 0) & (d < WIDTH)) & (ask[:, :, None] == ask[:, None, :]) & on[:, None, :]
        z = torch.bmm(left, right.transpose(1, 2)).float() / sqrt(R)
        z = z + u + v.transpose(1, 2) + self.length[d.clamp(0, WIDTH - 1)]
        return z.masked_fill(~valid, -torch.inf)


def objective(scores, answers):
    """Allow repeated matches. Each valid endpoint pair occurs once."""
    t = scores.flatten(1)
    ix = answers[:, :, 0] * scores.size(-1) + answers[:, :, 1]
    valid = answers[:, :, 0] >= 0
    keep = t.gather(1, ix.clamp_min(0)).masked_fill(~valid, -torch.inf)
    return torch.logsumexp(t, 1) - torch.logsumexp(keep, 1), ((t.argmax(1)[:, None] == ix) & valid).any(
        1
    )


@dataclass(frozen=True)
class Span:
    field: str
    begin: int
    end: int
    chosen: Folio
    probability: float
    next_probability: float

    def receipt(self):
        return dict(
            field=self.field,
            begin=self.begin,
            end=self.end,
            pixels=self.chosen.fingerprint,
            probability=self.probability,
            next_probability=self.next_probability,
        )


class Locator:
    def __init__(self, net, mode):
        if mode not in INPUTS:
            raise ValueError("No such cell representation")
        self.net = net.eval().requires_grad_(False)
        self.mode = mode
        self.device = next(net.parameters()).device

    @classmethod
    def load(cls, path, expected, mode, device="cpu"):
        from safetensors.torch import load

        blob = Path(path).read_bytes()
        if not expected or sha256(blob).hexdigest() != expected:
            raise ValueError("Unverified weights")
        net = Finder()
        net.load_state_dict(load(blob), strict=True)
        return cls(net.to(device), mode)

    @torch.inference_mode()
    def select(self, question: Folio, subject: Folio | None = None):
        if (
            not isinstance(question, Folio)
            or len(question) == 0
            or (subject is not None and not isinstance(subject, Folio))
        ):
            raise ValueError("A nonempty question and optional subject stream are required")
        a = len(question)
        n = a + (len(subject) if subject is not None else 0)
        if n > LIMIT:
            raise ValueError(f"Use at most {LIMIT} combined glyphs")
        x = features(question.cells + (() if subject is None else subject.cells), self.mode)
        split = torch.tensor([a, n], device=self.device)
        logits = self.net(x[None].to(self.device), split[:1], split[1:])[0]
        mass = logits.flatten().softmax(0)
        if not torch.isfinite(mass).all():
            raise ValueError("Invalid distribution")
        i, j = divmod(int(logits.argmax()), n)
        p = mass.topk(min(len(mass), 2)).values.tolist()
        if i < a:
            field = "question"
            if j >= a:
                raise ValueError("Invalid cross-field prediction")
            f = question
        else:
            field = "subject"
            i -= a
            j -= a
            f = subject
        return Span(field, i, j + 1, f.take(range(i, j + 1)), p[0], p[1] if len(p) > 1 else 0.0)
