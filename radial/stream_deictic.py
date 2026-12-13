"""Small visual question pointer. Preserve the original selected strokes verbatim.

Both the name and the referring expression arrive as glyphs. No character
labels, token ids, recognized words, or dictionary queries enter forward().
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .stream_folio import Folio
from .stream_spot import LIMIT, WIDTH, Span, ink, code

DIM = 96
KEY = 24
HEADS = 4
SOFT = 0.25


def picture(g):
    return np.concatenate((ink(g), code(g)))


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.pre = nn.LayerNorm(DIM)
        self.local = nn.Conv1d(DIM, DIM * 2, 3, padding=dilation, dilation=dilation, groups=8)
        self.mix = nn.Linear(DIM, DIM)
        self.norm = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.projection = nn.Linear(DIM, DIM)
        self.ff = nn.Sequential(
            nn.LayerNorm(DIM), nn.Linear(DIM, 2 * DIM), nn.GELU(), nn.Linear(2 * DIM, DIM)
        )

    def forward(self, x, valid, cos, sin):
        b, n, _ = x.shape
        local = (self.pre(x) * valid[:, :, None]).transpose(1, 2)
        x = x + self.mix(F.glu(self.local(local), dim=1).transpose(1, 2))
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, HEADS, -1).permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = cos.to(q), sin.to(q)
        out = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v, attn_mask=valid[:, None, None, :]
        )
        x = x + self.projection(out.transpose(1, 2).reshape(b, n, DIM))
        return x + self.ff(x)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        # Equalize the two views before using them jointly.
        self.image = nn.Sequential(nn.Linear(256, DIM, bias=False), nn.LayerNorm(DIM))
        self.stable = nn.Sequential(nn.Linear(256, DIM, bias=False), nn.LayerNorm(DIM))
        self.region = nn.Linear(6, DIM)
        self.layers = nn.ModuleList(Block(k) for k in (1, 2, 1))
        self.head = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, KEY * 2 + 2))
        self.length = nn.Parameter(torch.zeros(WIDTH))
        phase = torch.outer(
            torch.arange(LIMIT).float(),
            256 ** (-torch.arange(0, DIM // HEADS, 2).float() / (DIM // HEADS)),
        )
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def forward(self, shape, qsize, total):
        n = shape.shape[1]
        pos = torch.arange(n, device=shape.device)
        active = pos[None] < total[:, None]
        question = pos[None] < qsize[:, None]
        start = pos[None] - torch.where(question, 0, qsize[:, None])
        end = torch.where(question, qsize[:, None], total[:, None]) - pos[None] - 1
        side = torch.stack([question, ~question, start == 0, end == 0, start / 64, end / 64], -1).float()
        x = self.image(shape[:, :, :256]) + self.stable(shape[:, :, 256:]) + self.region(side)
        for layer in self.layers:
            x = layer(x, active, self.cos[:n], self.sin[:n])
        left, right, a, b = self.head(x).split([KEY, KEY, 1, 1], -1)
        value = torch.bmm(left, right.transpose(1, 2)).float() / math.sqrt(KEY)
        gap = pos[None, :] - pos[:, None]
        score = value + a.float() + b.transpose(1, 2).float() + self.length[gap.clamp(0, WIDTH - 1)]
        legal = (
            (gap >= 0)
            & (gap < WIDTH)
            & active[:, None, :]
            & (question[:, :, None] == question[:, None, :])
        )
        return score.masked_fill(~legal, -torch.inf)


def relation(scores, preferred, alternate):
    """Members of each pair have the same two spans, with their roles reversed."""
    n = scores.size(-1)
    indices = torch.stack([v[:, 0] * n + v[:, 1] for v in (preferred, alternate)], 1)
    a, b = scores.flatten(1).gather(1, indices).unbind(1)
    gain = (a - b).reshape(-1, 2).sum(1)
    return F.softplus(-gain).repeat_interleave(2)


class Pointer:
    mode = "deictic"

    def __init__(self, net):
        self.net = net.eval().requires_grad_(False)
        self.device = next(net.parameters()).device

    @classmethod
    def load(cls, path, expected, device="cpu"):
        from safetensors.torch import load

        data = Path(path).read_bytes()
        if not expected or sha256(data).hexdigest() != expected:
            raise ValueError("Question pointer checksum mismatch")
        model = Reader()
        model.load_state_dict(load(data), strict=True)
        return cls(model.to(device))

    @torch.inference_mode()
    def select(self, question: Folio, subject: Folio | None = None):
        if (
            not isinstance(question, Folio)
            or not len(question)
            or (subject is not None and not isinstance(subject, Folio))
        ):
            raise ValueError("A nonempty question and optional subject are required")
        cells = question.cells + (() if subject is None else subject.cells)
        q, n = len(question), len(cells)
        if n > LIMIT:
            raise ValueError(f"Use at most {LIMIT} glyphs including the subject")
        x = torch.from_numpy(np.stack([picture(g) for g in cells])).unsqueeze(0).to(self.device)
        lengths = torch.tensor([q, n], device=self.device)
        table = self.net(x, lengths[:1], lengths[1:])[0].flatten()
        p = table.softmax(0)
        if not torch.isfinite(p).all():
            raise ValueError("Nonfinite answer probabilities")
        i, j = divmod(int(table.argmax()), n)
        mass = p.topk(min(2, p.numel())).values.tolist()
        if i < q and j < q:
            field, stream = "question", question
        elif i >= q and subject is not None:
            field, stream = "subject", subject
            i, j = i - q, j - q
        else:
            raise ValueError("Cross-field pointer")
        return Span(
            field, i, j + 1, stream.take(range(i, j + 1)), mass[0], mass[1] if len(mass) > 1 else 0.0
        )
