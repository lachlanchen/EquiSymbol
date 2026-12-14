"""A visual context encoder. Its spelling decoder receives only a 16×16 ink array.

Each input position holds one 384-dimensional optical observation. Structural
positions have no measured content. Consecutive groups occupy a single attention
position, but keep separate channels and separate addresses for output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .stream_scalar import RADIX, modes

GLYPH, TURN, MASK, PAD = range(4)
INK = 16
AREA = INK * INK
EYE = 384


@dataclass(frozen=True)
class Configuration:
    channels: int = 128
    stride: int = 4
    restore: int = 256
    hidden: int = 1344
    heads: int = 8
    depth: int = 12
    groups: int = 1024

    @property
    def width(self):
        return self.channels * self.stride

    def __post_init__(self):
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 1 for x in asdict(self).values()):
            raise ValueError("Only positive shape dimensions")
        if self.width % (2 * self.heads):
            raise ValueError("Expected complete rotation pairs")


def angles(cfg):
    d = cfg.width // cfg.heads
    phase = torch.outer(
        torch.arange(cfg.groups).float(), 10000.0 ** (-torch.arange(0, d, 2).float() / d)
    )
    return torch.stack([phase.cos(), phase.sin()])[:, None, :, None, :]


def rotate(x, cs):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cs[0] - b * cs[1], b * cs[0] + a * cs[1]), dim=-1)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.first = nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.mix = nn.Linear(d, d, bias=False)
        self.second = nn.LayerNorm(d, bias=False)
        self.gate = nn.Linear(d, 2 * cfg.hidden, bias=False)
        self.contract = nn.Linear(cfg.hidden, d, bias=False)
        for item in (self.qkv, self.gate):
            nn.init.normal_(item.weight, std=0.02)
        for item in (self.mix, self.contract):
            nn.init.normal_(item.weight, std=0.02 / sqrt(2 * cfg.depth))

    def forward(self, x, cs, valid=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.first(x)).reshape(b, t, 3, self.heads, d // self.heads).unbind(2)
        cs = cs.to(q.dtype)
        y = F.scaled_dot_product_attention(
            rotate(q, cs).transpose(1, 2),
            rotate(k, cs).transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=valid,
            is_causal=False,
        )
        x = x + self.mix(y.transpose(1, 2).reshape(b, t, d))
        g, u = self.gate(self.second(x)).chunk(2, -1)
        return x + self.contract(F.silu(g) * u)


class Context(nn.Module):
    """No token IDs, Unicode table, language checkpoint or optical labels."""

    def __init__(self, cfg=Configuration()):
        super().__init__()
        self.cfg = cfg
        self.optical = nn.Sequential(
            nn.LayerNorm(EYE),
            nn.Linear(EYE, 2 * cfg.channels),
            nn.GELU(),
            nn.Linear(2 * cfg.channels, cfg.channels),
            nn.LayerNorm(cfg.channels),
        )
        self.special = nn.Embedding(4, cfg.channels, padding_idx=0)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.depth)])
        self.finish = nn.LayerNorm(cfg.width)
        self.separate = nn.Linear(cfg.width, cfg.stride * cfg.restore, bias=False)
        self.skip = nn.Linear(cfg.channels, cfg.restore, bias=False)
        self.out = nn.LayerNorm(cfg.restore)
        self.register_buffer("angle", angles(cfg), persistent=False)

    def images(self, glyphs, roles):
        if glyphs.ndim != 3 or glyphs.size(-1) != EYE or roles.shape != glyphs.shape[:2]:
            raise ValueError("Each physical position needs one optical row and one structural flag")
        if roles.dtype not in (torch.int32, torch.int64):
            raise ValueError("Use integer structural roles")
        visual = self.optical(glyphs)
        return torch.where(roles[..., None] == GLYPH, visual, self.special(roles).to(visual.dtype))

    def forward(self, glyphs, roles, *, features=None, attend=None):
        x = self.images(glyphs, roles)
        if features is not None:
            if features.shape != x.shape:
                raise ValueError("Feature slots and image slots differ")
            x = x + features.to(x.dtype)
        b, t, _ = x.shape
        step = self.cfg.stride
        if t == 0 or t % step or t > self.cfg.groups * step:
            raise ValueError("Pad to a complete group within capacity")
        cs = self.angle[:, :, : t // step]
        valid = None
        if attend is not None:
            if attend.shape != roles.shape or attend.dtype != torch.bool:
                raise ValueError("Use a boolean attendance flag for each position")
            valid = attend.view(b, -1, step).any(-1)[:, None, None, :]
        group = x.reshape(b, t // step, -1)
        for layer in self.layers:
            group = layer(group, cs, valid)
        separated = self.separate(self.finish(group)).reshape(b, t, -1)
        return self.out(separated + self.skip(x))


class Paint(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.paint = nn.Sequential(
            nn.Linear(cfg.restore, 2 * cfg.restore), nn.GELU(), nn.Linear(2 * cfg.restore, AREA)
        )
        nn.init.constant_(self.paint[-1].bias, -1.8)

    def forward(self, x):
        # The next operation sees exactly the public, integer-valued image
        # divided by 255. The training derivative is straight-through at rounding.
        unit = self.paint(x).float().sigmoid()
        rounded = (unit * 255).round() / 255.0
        return rounded.detach() + (unit - unit.detach())


class Names(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(
            nn.LayerNorm(AREA, eps=1.0e-4), nn.Linear(AREA, 768), nn.GELU(), nn.Linear(768, sum(RADIX))
        )

    def forward(self, ink):
        return self.predict(ink)

    def interpret(self, pixels):
        """Unpack a glyph from a caller, with zero ink white and 255 black."""
        if pixels.dtype != torch.uint8 or pixels.ndim < 2 or pixels.shape[-2:] != (INK, INK):
            raise ValueError("Use 16 by 16 unsigned ink bytes")
        return modes(self(pixels.flatten(-2).float() / 255.0))


def pick(values, sites):
    """Ordered positions within each row, no sorting or deduplication."""
    if values.ndim != 3 or sites.ndim != 2 or sites.shape[0] != values.shape[0]:
        raise ValueError("Misaligned sites")
    return values.gather(1, sites[..., None].expand(-1, -1, values.size(-1)))


class Painter(nn.Module):
    def __init__(self, cfg=Configuration()):
        super().__init__()
        self.context = Context(cfg)
        self.canvas = Paint(cfg)
        self.names = Names()

    def sizes(self):
        out = {k: sum(v.numel() for v in m.parameters()) for k, m in self.named_children()}
        return out | {"total": sum(out.values())}

    def forward(self, glyphs, roles, sites, *, attend=None):
        whole = self.context(glyphs, roles, attend=attend)
        ink = self.canvas(pick(whole, sites))
        return ink, self.names(ink)

    @torch.inference_mode()
    def draw(self, glyphs, roles, sites, *, attend=None):
        ink, _ = self.forward(glyphs, roles, sites, attend=attend)
        return (ink * 255).round().byte().unflatten(-1, (INK, INK))
