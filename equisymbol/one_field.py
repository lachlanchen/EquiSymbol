"""One visual language body with a choice of optical measurement for each page.

Only the document path adds a correction. Neither the layout signal nor a
second copy of the language weights travels with a direct glyph stream.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_image_pointer import joint
from radial.stream_visual_quotation import frame, INTERACTION
from radial.stream_visual_encoder import GLYPH, pick
from . import scan_pixels, scan_reader
from .context_reader import STEPS
from .grouped_reading import Field as Body

SIDE = 96
CORRECTIONS = 185602
ROUTER = 13449
LARGE = 2127532032
RANK = 32


def thumbnail(raw):
    """Ink coverage only. Ignore aspect ratios and bypass the question."""
    ink = scan_pixels.picture(raw)
    return cv2.resize(ink, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


class Layout(nn.Module):
    def __init__(self):
        super().__init__()
        trunk = []
        n = 1
        for width in [8, 16, 24, 40]:
            trunk.extend([nn.Conv2d(n, width, 3, 2, 1), nn.SiLU()])
            n = width
        self.scan = nn.Sequential(*trunk)
        self.pick = nn.Linear(n, 1)
        if sum(p.numel() for p in self.parameters()) != ROUTER:
            raise ArithmeticError("Unexpected detector size")

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (1, SIDE, SIDE):
            raise ValueError("Supply square ink measurements")
        return self.pick(self.scan(x).mean((2, 3))).squeeze(-1)

    @torch.inference_mode()
    def measure(self, raw):
        if self.training:
            raise ValueError("Restore a calibrated layout detector first")
        grid = torch.from_numpy(thumbnail(raw)).to(self.pick.weight.device)
        logit = self(grid.float()[None, None] / 255).item()
        if not np.isfinite(logit):
            raise ArithmeticError("Invalid measurement")
        return logit


class Residual(nn.Module):
    def __init__(self, d, layout):
        super().__init__()
        self.to_rank = nn.Linear(d + layout, RANK, bias=False)
        self.out = nn.Linear(RANK, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, h, xy):
        normalized = F.layer_norm(h, h.shape[-1:])
        joint = torch.cat((normalized, xy.to(normalized.dtype)), dim=-1)
        return h + self.out(F.gelu(self.to_rank(joint))).to(h.dtype)


class Document(scan_reader.Spatial):
    """The original body object is shared by identity with every other task."""

    def __init__(self, body):
        if (
            not isinstance(body, Body)
            or body.kind != "deletion"
            or body.training
            or any(p.requires_grad for p in body.parameters())
        ):
            raise ValueError("Require the single-layer frozen paragraph reader")
        super().__init__(body, "spatial")
        self.stages = nn.ModuleList(Residual(512, 20) for _ in range(4))
        self.last = Residual(256, 5)
        self.ends = nn.Linear(256, 2 + 2 * INTERACTION)
        nn.init.zeros_(self.ends.bias)
        nn.init.zeros_(self.ends.weight)
        self.length = nn.Parameter(torch.zeros_like(body.length, device="cpu"))
        if sum(p.numel() for p in self.additional().values()) != CORRECTIONS:
            raise ArithmeticError("Unexpected document parameter count")

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def additional(self):
        return {k: p for k, p in self.named_parameters() if not k.startswith("base.")}

    def assign(self, weights):
        offered = self.additional()
        if weights.keys() != offered.keys() or any(
            weights[k].shape != p.shape
            or weights[k].dtype != p.dtype
            or not torch.isfinite(weights[k]).all()
            for k, p in offered.items()
        ):
            raise ValueError("Incomplete or invalid document parameters")
        with torch.no_grad():
            for k, p in offered.items():
                p.copy_(weights[k])
        return self

    def states(self, f, bank):
        keys, marks, xy, sizes = f
        b, t = keys.shape
        if (
            not 1 <= b <= 32
            or marks.shape != (b, t, 18)
            or xy.shape != (b, t, 5)
            or bank.ndim != 2
            or bank.shape[1] != 384
            or sizes.shape != (b, 2)
            or keys.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Inconsistent document geometry")
        net = self.base
        encoder = net.encoder
        addr, role, live, dst, valid = frame(sizes, t, 4)
        torch._assert_async(((keys >= 0) & (keys < len(bank))).all(), "Unknown observation index")
        physical = bank[keys].float().masked_fill((keys == 0)[..., None], 0)
        places, coords = marks.float() / 255, xy.float() / 127

        def visible(data):
            return pick(data, addr).masked_fill((role != GLYPH)[..., None], 0)

        positions = visible(coords)
        raw = encoder.images(visible(physical), role)
        x = raw + (net.early(visible(places)) + self.before(positions)).to(raw.dtype)
        h = x.reshape(b, -1, 512)
        xy_group = positions.reshape(b, -1, 20)
        am = live.reshape(b, -1, 4).any(-1)[:, None, None, :]
        cs = encoder.angle[:, :, : h.size(1)]
        for j in STEPS:
            h = self.stages[j](encoder.layers[j](h, cs, am), xy_group)
        z = encoder.separate(encoder.finish(h)).reshape(b, x.size(1), 256)
        stream = encoder.out(z + encoder.skip(x))
        y = pick(stream, dst) + net.late(places) + self.after(coords)
        for layer in net.blocks:
            y = layer(y, net.phase[:, :, :t], valid[:, None, None, :])
        return self.last(y, coords).masked_fill(~valid[..., None], 0)

    def forward(self, f, bank):
        state = self.states(f, bank)
        norm = self.base.ends[0](state)
        z = self.base.ends[2](norm) + self.ends(norm)
        a, b, q, k = z.split([1, 1, INTERACTION, INTERACTION], -1)
        return joint(
            a[..., 0], b[..., 0], q, k, self.base.length + self.length, f.sizes[:, 0], f.sizes.sum(-1)
        )
