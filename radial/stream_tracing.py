"""Read an ink rubbing and propose a visual explanation in the same open glyph stream.

This is a learned reconstruction. It cannot substantiate a disputed stroke.
All strokes are predicted from pixels. No palette of letters is consulted.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load

from .stream_folio import Glyph, Folio
from .stream_engine import HERE

SIZE = 64


def layer(a, b, k=3, s=1, enable=True):
    modules = [nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b)]
    if enable:
        modules.append(nn.SiLU())
    return nn.Sequential(*modules)


class Block(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.path = nn.Sequential(layer(size, size), layer(size, size, enable=False))

    def forward(self, x):
        return F.silu(x + self.path(x))


def down(a, b, depth=1):
    return nn.Sequential(layer(a, b, s=2), *[Block(b) for _ in range(depth)])


class Join(nn.Module):
    def __init__(self, coarse, skip):
        super().__init__()
        self.narrow = layer(coarse, skip, 1)
        self.up = nn.Sequential(layer(2 * skip, skip), Block(skip))

    def forward(self, x, y):
        up = F.interpolate(self.narrow(x), size=y.shape[-2:], mode="nearest")
        return self.up(torch.cat((up, y), 1))


class Brush(nn.Module):
    """A convolutional visual motor with joint coarse and local decoding."""

    def __init__(self):
        super().__init__()
        t = torch.arange(SIZE, dtype=torch.float32) / 31.5 - 1
        self.register_buffer(
            "coordinates", torch.stack(torch.meshgrid(t, t, indexing="ij"))[None], persistent=False
        )
        self.local = nn.Sequential(layer(8, 16), Block(16))
        self.second = down(16, 32)
        self.third = down(32, 64, 2)
        self.bottom = down(64, 128, 2)
        self.u = Join(128, 64)
        self.v = Join(64, 32)
        self.w = Join(32, 16)
        self.ink = nn.Conv2d(16, 1, 1)
        self.summary = nn.Conv2d(64, 1, 1)

    def fields(self, pixels):
        x = pixels.float().reshape(-1, 1, SIZE, SIZE) / 255.0
        contrast = x - x.mean(dim=(-2, -1), keepdim=True)
        contrast = contrast * torch.rsqrt(contrast.square().mean((-2, -1), keepdim=True) + 0.0025)
        a, b, c = [F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False) for k in (3, 9, 17)]
        return torch.cat(
            [
                x,
                contrast,
                (x - a) * 6,
                (x - b) * 4,
                (x - c) * 3,
                b - c,
                self.coordinates.expand(x.shape[0], -1, -1, -1),
            ],
            1,
        ).contiguous(memory_format=torch.channels_last)

    def forward(self, pixels):
        z = self.local(self.fields(pixels))
        x = self.second(z)
        y = self.third(x)
        t = self.u(self.bottom(y), y)
        logits = self.ink(self.w(self.v(t, x), z))
        return logits[:, 0].float(), self.summary(t)[:, 0].float()


def patch(cell):
    """Preserve aspect ratio with a border chosen from this impression."""
    im = cell.original()
    if im.getextrema()[-1] != (255, 255):
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.getchannel("A"))
        im = bg
    gray = im.convert("L")
    w, h = gray.size
    if (w, h) == (SIZE, SIZE):
        return np.asarray(gray)
    plane = np.asarray(gray)
    border = np.concatenate((plane[0], plane[-1], plane[:, 0], plane[:, -1]))
    dim = tuple(max(1, round(v * SIZE / max(w, h))) for v in (w, h))
    canvas = Image.new("L", (SIZE, SIZE), int(np.median(border)))
    canvas.paste(
        gray.resize(dim, Image.Resampling.BILINEAR), ((SIZE - dim[0]) // 2, (SIZE - dim[1]) // 2)
    )
    return np.asarray(canvas)


def visual(mask):
    if mask.dtype != np.bool_ or mask.ndim != 3 or mask.shape[1:] != (SIZE, SIZE):
        raise ValueError("Expected binary 64-pixel masks")
    return Folio(
        tuple(
            Glyph.from_image(Image.fromarray(np.uint8(~p) * 255), method="reconstruction") for p in mask
        )
    )


def read_pixels(raster):
    if raster.ndim != 3 or raster.dtype != np.uint8 or raster.shape[1:] != (SIZE, SIZE):
        raise ValueError("Expected unsigned grayscale cells")
    return Folio(tuple(Glyph.from_image(Image.fromarray(p)) for p in raster))


@dataclass(frozen=True)
class Drawing:
    original: Folio
    output: Folio
    logits: np.ndarray
    cutoff: float

    def transmit(self, joint):
        recovered, audit = joint.transfer(self.output)
        if recovered.cells.fingerprint != self.output.fingerprint:
            raise RuntimeError("Changed drawing")
        return recovered.cells, audit


class Tracer:
    def __init__(self, net, cutoff):
        if not 0.0 < cutoff < 1.0:
            raise ValueError("Inadmissible ink threshold")
        self.net = net.eval()
        self.cutoff = float(cutoff)

    @classmethod
    def load(cls, pin, *, root=HERE, device="cpu"):
        raw = (Path(root) / "evidence/stream-v1/tracing/fit.json").read_bytes()
        if not pin or sha256(raw).hexdigest() != pin:
            raise ValueError("Unidentified tracer")
        metadata = json.loads(raw)
        source = Path(root) / ".local/stream-v1/tracing/brush.safetensors"
        data = source.read_bytes()
        if metadata["weights"] != sha256(data).hexdigest():
            raise ValueError("Unknown visual motor")
        net = Brush()
        net.load_state_dict(load(data), strict=True)
        net.to(device, memory_format=torch.channels_last)
        return cls(net, metadata["chosen"]["cutoff"])

    @torch.inference_mode()
    def predict(self, glyphs, batch=64):
        if not isinstance(glyphs, Folio):
            raise TypeError("A stream of visual cells is required")
        if not 1 <= batch <= 512 or len(glyphs) > 2048:
            raise ValueError("Split the stream")
        values = np.zeros((len(glyphs), SIZE, SIZE), dtype=np.float32)
        device = next(self.net.parameters()).device
        for start in range(0, len(glyphs), batch):
            plane = np.stack([patch(c) for c in glyphs.cells[start : start + batch]])
            logits = self.net(torch.from_numpy(plane).to(device))[0]
            values[start : start + len(plane)] = logits.cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Incomplete reconstruction")
        mask = values >= np.log(self.cutoff / (1 - self.cutoff))
        return Drawing(glyphs, visual(mask), values, self.cutoff)

    def __call__(self, glyphs):
        return self.predict(glyphs)
