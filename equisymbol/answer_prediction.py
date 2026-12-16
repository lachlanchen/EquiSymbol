"""A visual QA reader with a predictive representation in the deployed score.

Question and reading matter are anonymous glyph pictures. The local keys at
the ends of an interval come from the passage alone. A separate computation
sees both streams and predicts a pair of visual directions. The returned
glyphs are the actual source cells, including shapes without any text label.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_attention_transfer import SIDE
from radial.stream_glance import AREA
from radial.stream_image_pointer import CELLS, INTERVAL, Page, joint
from radial.stream_glance_reader import Reader as PictureReader
from radial.stream_thumbnail import Thumbnail
from radial.stream_visual_encoder import rotate

DIM = 96
HEADS = 3
ROLE = 32
DILATIONS = (1, 2, 4, 8)
MODES = ("direct", "predict", "displaced")
SCALE = 4.0


def parts(page: Page):
    i = torch.arange(page.source.size(1), device=page.sizes.device)
    question = i < page.sizes[:, :1]
    valid = i < page.sizes.sum(-1, keepdim=True)
    return question, valid


class Neighbours(nn.Module):
    """No wrap and no communication from question cells or padding into the page."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(DIM)
        self.expand = nn.Linear(DIM, 2 * DIM, bias=False)
        self.reduce = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x, question, live, step):
        g, u = self.expand(self.norm(x)).chunk(2, -1)
        before, here, after = u.chunk(3, -1)
        n = min(step, x.size(1))
        same = ((question[:, n:] == question[:, :-n]) & live[:, n:]).unsqueeze(-1)
        # Both endpoints in one of two contiguous parts guarantees that
        # there is no seam inside the skipped interval either.
        earlier = F.pad(before[:, :-n] * same, (0, 0, n, 0))
        later = F.pad(after[:, n:] * same, (0, 0, 0, n))
        moved = torch.cat((earlier, here, later), -1)
        return x + self.reduce(F.silu(g) * moved)


class Local(nn.Module):
    """The identical camera and stencil are used online and for intact EMA targets."""

    def __init__(self):
        super().__init__()
        self.eye = nn.Sequential(nn.Linear(AREA, 96), nn.GELU(), nn.Linear(96, 32), nn.LayerNorm(32))
        self.intake = nn.Linear(32, DIM)
        self.neighbours = nn.ModuleList([Neighbours(), Neighbours()])
        self.norm = nn.LayerNorm(DIM)
        self.keys = nn.Linear(DIM, 2 * ROLE, bias=False)

    def forward(self, pictures, question, live):
        x = self.intake(self.eye(pictures))
        for j, step in enumerate(DILATIONS):
            x = self.neighbours[j % 2](x, question, live, step)
        h = self.norm(x)
        keys = self.keys(h).float().unflatten(-1, (2, ROLE))
        return h, F.normalize(keys, dim=-1)


class Attention(nn.Module):
    """With no phase argument this is an order-free look at contextual question marks."""

    def __init__(self):
        super().__init__()
        self.a = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.mix = nn.Linear(DIM, DIM, bias=False)
        self.b = nn.LayerNorm(DIM)
        self.expand = nn.Linear(DIM, 4 * DIM, bias=False)
        self.reduce = nn.Linear(2 * DIM, DIM, bias=False)
        self.drop = nn.Dropout(0.08)

    def forward(self, x, keep, phase=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.a(x)).view(b, t, 3, HEADS, d // HEADS).unbind(2)
        if phase is not None:
            phase = phase.to(q.dtype)
            q, k = rotate(q, phase), rotate(k, phase)
        a = (
            F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=keep[:, None, None, :]
            )
            .transpose(1, 2)
            .reshape(b, t, d)
        )
        x = x + self.drop(self.mix(a))
        g, u = self.expand(self.b(x)).chunk(2, -1)
        return x + self.drop(self.reduce(F.silu(g) * u))


def compare(prediction, keys):
    """Cosine agreement across roles, keeping reductions in float32."""
    return (keys.float() * prediction[:, None].float()).sum(-1)


def pictures(page, bank):
    return bank[page.source].float().masked_fill((page.source == 0).unsqueeze(-1), 0.0)


class AnswerPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = Local()
        self.layout = nn.Linear(SIDE, DIM)
        self.pass_code = nn.Parameter(torch.randn(6, DIM) * 0.02)
        self.blocks = nn.ModuleList([Attention() for _ in range(3)])
        self.norm = nn.LayerNorm(DIM)
        self.ends = nn.Linear(DIM, 2 + 2 * ROLE)
        self.pool = nn.Linear(DIM, 2)
        self.directions = nn.Parameter(torch.randn(2, DIM, ROLE) * 0.03)
        self.length = nn.Parameter(-torch.arange(1, INTERVAL + 1).float().log())
        angle = torch.outer(
            torch.arange(CELLS).float(), 10000.0 ** (-torch.arange(0, ROLE, 2).float() / ROLE)
        )
        self.register_buffer(
            "phases", torch.stack([angle.cos(), angle.sin()])[:, None, :, None, :], persistent=False
        )

    def fields(self, page: Page, bank):
        """Return interval scores and predicted visual directions. No target input."""
        ix, layout, attention, sizes = page
        b, t = ix.shape
        if (
            not 1 <= b <= 32
            or not 2 <= t <= CELLS
            or attention is not None
            or sizes.shape != (b, 2)
            or layout.shape != (b, t, SIDE)
            or bank.ndim != 2
            or bank.size(1) != AREA
            or ix.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Require an anonymous question and passage")
        torch._assert_async(((ix >= 0) & (ix < len(bank))).all(), "Invalid picture address")
        torch._assert_async(((sizes > 0).all() & (sizes.sum(1) <= t).all()), "Empty or truncated input")
        q, live = parts(page)
        h, keys = self.local(pictures(page, bank), q, live)
        x = h + self.layout(layout.float() / 255)
        phase = self.phases[:, :, :t]
        for j in range(6):
            focused = j % 3 == 0
            x = self.blocks[j % 3](
                x + self.pass_code[j], q if focused else live, None if focused else phase
            )
        y = self.norm(x)
        weights = self.pool(y).float().masked_fill(~live[..., None], -torch.inf).softmax(1)
        # One pool for the first mark and one for the last. No access to
        # supervision, candidate intervals, spelling or the target encoder.
        with torch.autocast(device_type=y.device.type, enabled=False):
            summary = weights.transpose(1, 2) @ y.float()
            direction = torch.bmm(summary.transpose(0, 1), self.directions.float()).transpose(0, 1)
        pred = F.normalize(direction, dim=-1)
        endpoint, start, end = self.ends(y).split((2, ROLE, ROLE), -1)
        endpoint = endpoint.float() + SCALE * compare(pred, keys)
        scores = joint(
            endpoint[..., 0], endpoint[..., 1], start, end, self.length, sizes[:, 0], sizes.sum(-1)
        )
        return scores, pred

    def forward(self, page, bank):
        return self.fields(page, bank)[0]

    def size(self):
        return sum(v.numel() for v in self.parameters())


class Reader(PictureReader):
    """An interchangeable visual reader. select() returns untouched unlabelled pixels."""

    def __init__(self, net, *, arm, compiled=None, fit=None):
        if (
            not isinstance(net, AnswerPredictor)
            or net.training
            or any(p.requires_grad for p in net.parameters())
        ):
            raise ValueError("Use a frozen answer predictor")
        if arm not in MODES:
            raise ValueError("Unknown training arm")
        self.layer = net
        self.device = next(net.parameters()).device
        self.arm = arm
        self.sensor = Thumbnail(compiled=compiled)
        self.fit = fit

    @classmethod
    def load(cls, checkpoint, *, checksum, arm, device="cpu", compiled=None):
        """Load a pinned checkpoint. The anonymous image interface is identical for all arms."""
        from pathlib import Path
        from hashlib import sha256
        from safetensors.torch import load

        blob = Path(checkpoint).read_bytes()
        if sha256(blob).hexdigest() != checksum:
            raise ValueError("Unexpected answer weights")
        net = AnswerPredictor()
        net.load_state_dict(load(blob), strict=True)
        return cls(net.to(device).eval().requires_grad_(False), arm=arm, compiled=compiled, fit=checksum)
