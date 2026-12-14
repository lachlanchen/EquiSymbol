"""Let the sensor keep a complete sign before a line recognizer touches it.

A decision uses only the visual projection. Delivery always uses the original
colour and alpha samples, including those that were invisible in projection.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import log
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch
from torch import nn

from .stream_atlas import normalize
from .stream_folio import Folio, Glyph, size_ok
from .glyph_input import GlyphInput


BASE = Path(__file__).resolve().parents[1]
EVIDENCE = Path("evidence/stream-v1/open-print/one-sign")
WEIGHTS = Path("models/glyph-stream/reading/scalar/sign.safetensors")
DESIGN = "b6259a2f53354b4667eed0169a5cfe9dfb93f32a8615eb11d177b13993668ee0"
SIDE = 48


def measure(gray):
    """Carve away the display margin, retaining the original aspect cue."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 1:
        raise ValueError("Expected a nonempty greyscale image")
    h, w = gray.shape
    return normalize(gray), np.float32(np.clip(log(w / h), -3, 3))


def original(raw):
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 24 << 20:
        raise ValueError("Supply an image up to 24 MiB")
    with Image.open(BytesIO(raw)) as src:
        if src.width * src.height > 32_000_000 or getattr(src, "n_frames", 1) != 1:
            raise ValueError("Supply one still picture up to 32 megapixels")
        return ImageOps.exif_transpose(src).convert("RGBA")


def project(page):
    # Composite only the small model input. The caller retains the complete original.
    gray = Image.new("L", page.size, 255)
    gray.paste(page.convert("L"), mask=page.getchannel("A"))
    return measure(np.asarray(gray))


class Single(nn.Module):
    def __init__(self):
        super().__init__()
        cin = 1
        layers = []
        for cout, s in ((16, 2), (24, 2), (36, 2), (48, 1), (48, 2)):
            layers += [
                nn.Conv2d(cin, cout, 3, stride=s, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(),
            ]
            cin = cout
        self.features = nn.Sequential(*layers)
        self.decide = nn.Sequential(nn.Linear(48 * 9 + 1, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, squares, ratios):
        if squares.ndim != 3 or squares.shape[1:] != (48, 48) or ratios.shape != (squares.size(0),):
            raise ValueError("Require a 48 by 48 plane and one aspect cue per picture")
        h = self.features(squares[:, None].float() * (1 / 255)).flatten(1)
        return self.decide(torch.cat([h, ratios[:, None].to(h)], 1))[:, 0]


def cutoff(negatives):
    """At most floor(n/100) calibration pairs can be strictly above this score."""
    scores = np.asarray(negatives, dtype=np.float64)
    if (
        scores.ndim != 1
        or not len(scores)
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("No finite calibration probabilities")
    return max(0.8, float(np.sort(scores)[-1 - len(scores) // 100]))


@dataclass(frozen=True)
class Sensor:
    net: Single
    threshold: float
    weight_sha: str

    @classmethod
    def open(cls, file, pin, threshold, device="cpu"):
        if sha256(Path(file).read_bytes()).hexdigest() != pin or not 0.8 <= threshold <= 1:
            raise ValueError("Unverified sign sensor")
        net = Single()
        net.load_state_dict(load_file(str(file)), strict=True)
        return cls(net.eval().to(device), float(threshold), pin)

    @torch.inference_mode()
    def probability(self, page):
        plane, ratio = project(page)
        if not plane.any() or not size_ok(page.width + 9, page.height + 9):
            return 0.0
        device = next(self.net.parameters()).device
        xy = torch.from_numpy(plane[None]).to(device)
        aspect = torch.as_tensor([float(ratio)], dtype=torch.float32, device=device)
        p = self.net(xy, aspect).float().sigmoid().item()
        if not 0 <= p <= 1:
            raise ArithmeticError("Non-finite sign score")
        return p


class AutoInput(GlyphInput):
    """Automatic dispatch for all raw pictures. Text and already separated cells bypass it."""

    def __init__(self, sensor, **options):
        super().__init__(**options)
        self.sensor = sensor

    def part(self, value):
        if not isinstance(value, bytes):
            return super().part(value)
        im = original(value)
        p = self.sensor.probability(im)
        if p > self.sensor.threshold:
            w, h = im.size
            page = Folio((Glyph.from_image(im),))
            index = dict(
                kind="image",
                mode="whole",
                source=sha256(value).hexdigest(),
                size=(w, h),
                turns=0,
                skew=0.0,
                boxes=((0, 0, w, h),),
                origins=(0,),
            )
        else:
            page, index = super().part(value)
        return page, dict(
            **index,
            whole_probability=p,
            whole_threshold=self.sensor.threshold,
            whole_model=self.sensor.weight_sha,
        )
