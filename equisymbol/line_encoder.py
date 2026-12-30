"""A print-to-glyph camera with an optional training-only context predictor."""

import math
from functools import lru_cache

import torch
from torch import nn
import torch.nn.functional as F

from .line_alphabet import CLASSES, HEIGHT, STRIDE

DIM = 192
HEADS = 6
LAYERS = 4
MASK_SPAN = 16


@lru_cache(maxsize=4)
def basis(classes=CLASSES):
    """Columns form an orthonormal basis of the zero-sum subspace."""
    if not 2 <= classes <= 512:
        raise ValueError("Invalid alphabet")
    h = torch.zeros(classes, classes - 1, dtype=torch.float64)
    for j in range(1, classes):
        h[:j, j - 1] = 1 / math.sqrt(j * (j + 1))
        h[j, j - 1] = -j * h[0, j - 1]
    return h


def conv(d, k=3, step=1, inside=None):
    return nn.Sequential(
        nn.Conv2d(inside or d, d, k, step, padding=k // 2, bias=False),
        nn.BatchNorm2d(d),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(
            conv(d), nn.Conv2d(d, d, 3, padding=1, bias=False), nn.BatchNorm2d(d)
        )

    def forward(self, x):
        return F.silu(self.f(x) + x)


class Scan(nn.Module):
    def __init__(self):
        super().__init__()
        # Preserve the horizontal axis from layer two onward.
        self.network = nn.Sequential(
            conv(32, step=2, inside=1),
            conv(64, step=2, inside=32),
            Residual(64),
            conv(96, step=(2, 1), inside=64),
            Residual(96),
            conv(128, step=(2, 1), inside=96),
            nn.Conv2d(128, DIM, (2, 1), bias=False),
            nn.BatchNorm2d(DIM),
        )

    def forward(self, image):
        if (
            image.ndim != 3
            or image.shape[1] != HEIGHT
            or image.shape[2] % STRIDE
            or image.dtype != torch.uint8
        ):
            raise ValueError("Use horizontal byte-valued ink strips")
        x = (image[:, None].float() * (1 / 127.5) - 1.0).contiguous(
            memory_format=torch.channels_last
        )
        x = self.network(x).squeeze(2).transpose(1, 2).contiguous()
        return x


class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Conv1d(DIM, DIM, 7, padding=3, groups=DIM, bias=False)
        self.qkv = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM * 3))
        self.merge = nn.Linear(DIM, DIM)
        self.expand = nn.Sequential(
            nn.LayerNorm(DIM),
            nn.Linear(DIM, DIM * 3),
            nn.GELU(),
            nn.Linear(DIM * 3, DIM),
        )

    def forward(self, x):
        b, t, d = x.shape
        h = x + self.local(x.transpose(1, 2)).transpose(1, 2)
        query, key, value = (
            self.qkv(h)
            .reshape(b, t, 3, HEADS, d // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        relation = F.scaled_dot_product_attention(query, key, value)
        out = h + self.merge(relation.transpose(1, 2).reshape(b, t, d))
        return out + self.expand(out)


class Eye(nn.Module):
    def __init__(self):
        super().__init__()
        self.scan = Scan()
        self.context = nn.Sequential(
            *(Read() for _ in range(LAYERS)), nn.LayerNorm(DIM)
        )
        self.map = nn.Linear(DIM, CLASSES - 1)
        self.register_buffer("contrast", basis().float(), persistent=False)

    def score(self, h):
        return F.linear(self.map(h), self.contrast)

    def forward(self, img):
        return self.score(self.context(self.scan(img)))


class Predictor(nn.Module):
    """Predict masked, overlapping feature bins from surrounding visual context."""

    def __init__(self):
        super().__init__()
        self.occlusion = nn.Parameter(torch.empty(DIM))
        nn.init.normal_(self.occlusion, std=0.5)
        self.readout = nn.Sequential(
            nn.Linear(DIM, DIM * 2), nn.GELU(), nn.Linear(DIM * 2, DIM)
        )

    def predict(self, eye, pixels, hide):
        masked = torch.where(hide[:, :, None], self.occlusion.to(pixels.dtype), pixels)
        return self.readout(eye.context(masked))

    def forward(self, eye, teacher, clean, pixels, hide):
        with torch.no_grad():
            target = teacher.context(teacher.scan(clean)).float()
            target = F.layer_norm(target, (DIM,))
        estimate = self.predict(eye, pixels, hide)
        error = (target - estimate.float()).square().mean(dim=-1)
        return (error * hide).sum() / hide.sum().clamp_min(1)


def positions(x, step, rng):
    """Mask about a quarter of the horizontal strip, including printed targets."""
    b, t, _ = x.shape
    n = math.ceil(t / MASK_SPAN) + 1
    # Jitter the block boundary between successive updates.
    mask = torch.rand((b, n), generator=rng, device=x.device) < 0.25
    offset = step % MASK_SPAN
    return mask.repeat_interleave(MASK_SPAN, dim=1)[:, offset : offset + t]
