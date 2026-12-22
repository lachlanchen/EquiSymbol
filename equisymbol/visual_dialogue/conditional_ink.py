"""An entire page, an optional question and an optional reply, each presented as ink.

A site owns one rectangle shared by the blank, question and answer laws.
The compact path has no text input, external recogniser or generative backbone.
"""

from __future__ import annotations
from pathlib import Path
from typing import NamedTuple
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from . import word_vision as w, glyph_query as g

SIDE = 640
SMALL = SIDE // 4
GRID = SIDE // 8
SITES = GRID**2
WIDTH = 128
QWIDTH = 3
QGAIN = 16.0
AGAIN = 20.0
WEIGHTS = Path("models/glyph-stream/conditional-ink/field.safetensors")


def photograph(photo):
    if not isinstance(photo, Image.Image) or photo.width * photo.height > 32_000_000:
        raise ValueError("Use a photo up to 32 megapixels")
    grey, (a, b, x, y) = g.view(g.gray(photo), SIDE)
    rgb = np.full((SIDE, SIDE, 3), 127, np.uint8)
    rgb[b : b + y, a : a + x] = cv2.resize(
        np.asarray(photo.convert("RGB")),
        (x, y),
        interpolation=cv2.INTER_AREA
        if photo.width * photo.height > x * y
        else cv2.INTER_LINEAR,
    )
    colour = cv2.cvtColor(
        cv2.resize(rgb, (SMALL, SMALL), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2YCrCb,
    )
    return (
        grey[None],
        np.ascontiguousarray(colour[:, :, 1:].transpose(2, 0, 1)),
        np.array((a, b, a + x, b + y), np.float32),
    )


def question(strip):
    """An ordered stream. Keep the two-dimensional strokes, remove side information."""
    if strip is None or not 1 <= len(strip.cells) <= 8192:
        raise ValueError("An actual strip is required")
    height = max(x.height for x in strip.cells)
    width = sum(x.width for x in strip.cells)
    if height * width > 32_000_000:
        raise ValueError("Rescale the input strip")
    p = np.full((height, width), 255, np.uint8)
    cursor = 0
    for cell in strip.cells:
        y = (height - cell.height) // 2
        p[y : y + cell.height, cursor : cursor + cell.width] = g.gray(cell.original())
        cursor += cell.width
    left, t, x, y = cv2.boundingRect(cv2.compare(p, 238, cv2.CMP_LT))
    if x * y < 1:
        return None
    z = g.scale(p[t : t + y, left : left + x], g.W * QWIDTH - 8, g.H - 4)
    return np.stack(
        np.split(np.pad(z, ((2, 2), (4, 4)), constant_values=255), QWIDTH, axis=1)
    )


def answer(strip):
    return g.marks(strip)


def cue(x, n):
    if x is None:
        return np.full((n, g.H, g.W), 255, np.uint8)
    return x.reshape(n, g.H, g.W)


class Page(NamedTuple):
    blank: torch.Tensor
    key: torch.Tensor
    mark: torch.Tensor
    center: torch.Tensor
    span: torch.Tensor
    valid: torch.Tensor


class Observation(NamedTuple):
    delta: torch.Tensor
    direction: torch.Tensor
    present: torch.Tensor


def lattice(n=GRID):
    y, x = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) + 0.5,) * 2, indexing="ij"
    )
    return torch.stack((x, y), -1).reshape(1, n * n, 2)


def eligible(sites, frame):
    """True if the site's eight-pixel square touches the photo in positive area."""
    low, high = frame.float().unsqueeze(1).chunk(2, -1)
    return ((sites + 0.5 > low / 8) & (sites - 0.5 < high / 8)).all(-1)


def fitting(center, span, frame):
    c, d = frame[:, None, :2], frame[:, None, 2:] - frame[:, None, :2]
    p = (center * 8 - c) / d
    h = 4 * span / d
    return torch.cat((p - h, p + h), -1).clamp(0, 1)


def enclose(edges, size):
    """Map normalised edges outwards with a minimum of one real pixel."""
    z = np.asarray(edges, np.float64)
    size = np.asarray(size, np.int64)
    if (
        z.shape[-1] != 4
        or size.shape != (2,)
        or size.min() < 1
        or not (np.isfinite(z).all() and (z[..., 2:] >= z[..., :2]).all())
    ):
        raise ValueError("Invalid rectangle")
    z = np.clip(z, 0.0, 1.0)
    a = np.minimum(np.floor(z[..., :2] * size).astype(np.int64), size - 1)
    b = np.maximum(np.ceil(z[..., 2:] * size).astype(np.int64), a + 1)
    return np.concatenate((a, b), axis=-1)


def projection(n):
    return nn.Sequential(
        nn.Linear(n, 384),
        nn.LayerNorm(384),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(384, WIDTH, bias=False),
    )


def norm(x):
    return F.normalize(x.float(), dim=-1, eps=1e-6)


def trace_samples(z, center, span, steps):
    """Sample the long direction without moving the box to simplify prediction."""
    batch = len(z)
    cx = center.detach()
    wh = span.detach()
    major = wh[..., 0] >= wh[..., 1]
    direction = torch.stack((major, ~major), dim=-1) * wh
    where = cx[:, :, None, :] + steps * direction[:, :, None, :]
    grid = where * (2.0 / GRID) - 1.0
    sample = F.grid_sample(
        z.float(), grid, mode="bilinear", align_corners=False, padding_mode="zeros"
    )
    return sample.permute(0, 2, 3, 1).reshape(batch, GRID, GRID, -1).permute(0, 3, 1, 2)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = w.Detector()
        self.strips = w.Matcher()
        del self.strips.study
        del self.strips.frame
        self.stem = w.level(103, WIDTH, 1)
        self.spatial = nn.Sequential(w.conv(WIDTH + 4, WIDTH), w.Block(WIDTH))
        self.local = w.conv(96, 32, k=1)
        self.rectangle = nn.Sequential(w.conv(WIDTH, 64), nn.Conv2d(64, 5, 1))
        self.describe = nn.Sequential(
            w.conv(WIDTH + 5 * 32 + 2, 192, k=1),
            w.Block(192),
            nn.Conv2d(192, 2 * WIDTH, 1, bias=False),
        )
        self.ask = projection(QWIDTH * w.DIM)
        self.reply = projection(w.DIM)
        self.register_buffer("sites", lattice(), persistent=False)
        self.register_buffer(
            "offsets", torch.linspace(-0.36, 0.36, 5).view(1, 1, 5, 1), persistent=False
        )
        self.register_buffer("anchor", torch.tensor([12.0, 4.0]), persistent=False)

    def page(self, grey, colour, frame):
        d = self.detector
        z = ((grey.float() - 127.5) / 64).contiguous(memory_format=torch.channels_last)
        levels = []
        for layer, side in zip(d.tower, d.lateral, strict=True):
            z = layer(z)
            levels.append(side(z))
        z = levels.pop()
        for merge in d.merge:
            z = merge(F.interpolate(z, scale_factor=2, mode="nearest") + levels.pop())
        data = torch.cat(
            (z, d.finish(z), ((colour.float() - 128.0) / 48.0).to(z.dtype)), 1
        )
        y = self.stem(data)
        uv = self.sites.reshape(1, GRID, GRID, 2) * (2.0 / GRID) - 1.0
        pos = torch.cat((uv, uv.square()), 3).permute(0, 3, 1, 2)
        y = self.spatial(torch.cat((y, pos.to(y.dtype).expand(len(y), -1, -1, -1)), 1))
        joint = self.rectangle(y).permute(0, 2, 3, 1).reshape(-1, SITES, 5).float()
        center = self.sites + 8.0 * (joint[:, :, 1:3] / 8.0).tanh()
        logs = joint[:, :, 3:].clamp(-4.0, 4.0)
        span = self.anchor * logs.exp()
        plain = joint[:, :, 0]
        sample = trace_samples(self.local(z), center, span, self.offsets)
        size = logs.detach().reshape(-1, GRID, GRID, 2).permute(0, 3, 1, 2)
        context = self.describe(torch.cat((y, sample.to(y.dtype), size.to(y.dtype)), 1))
        f, g0 = norm(context.permute(0, 2, 3, 1).reshape(-1, SITES, 2, WIDTH)).unbind(
            dim=2
        )
        return Page(plain, f, g0, center, span, eligible(self.sites, frame))

    def encode(self, strips, role):
        if role not in ("question", "answer"):
            raise ValueError("Expected a visible question or answer")
        k = QWIDTH if role == "question" else 1
        if strips.ndim != 4 or tuple(strips.shape[1:]) != (k, g.H, g.W):
            raise ValueError("Incorrect strip dimensions")
        embed = self.strips(strips.flatten(0, 1)[:, None]).reshape(len(strips), -1)
        return self.direction(embed, strips, role)

    def direction(self, features, strips, role):
        branch = self.ask if role == "question" else self.reply
        present = (strips < 238).flatten(1).any(1)
        return norm(branch(features)) * present[:, None], present

    def apply_cue(self, page, code, role):
        cue, valid = code
        keys, weight = (page.key, QGAIN) if role == "question" else (page.mark, AGAIN)
        with torch.autocast(device_type=keys.device.type, enabled=False):
            inc = weight * torch.bmm(keys, cue.unsqueeze(2)).squeeze(2)
        return Observation(inc, cue, valid)

    def observe(self, page, strips, role):
        return self.apply_cue(page, self.encode(strips, role), role)

    def forward(self, grey, colour, frame, strips):
        page = self.page(grey, colour, frame)
        emb = self.strips(strips.flatten(0, 1)[:, None]).reshape(
            len(strips), QWIDTH + 1, -1
        )
        q = self.direction(emb[:, :QWIDTH].flatten(1), strips[:, :QWIDTH], "question")
        r = self.direction(emb[:, QWIDTH], strips[:, QWIDTH:], "answer")
        return (
            page,
            self.apply_cue(page, q, "question"),
            self.apply_cue(page, r, "answer"),
        )


def load(path=WEIGHTS, device="cpu", sha=None):
    from hashlib import sha256
    from safetensors.torch import load as decode

    raw = Path(path).read_bytes()
    if sha is not None and sha256(raw).hexdigest() != sha:
        raise ValueError("Unexpected field weights")
    state = decode(raw)
    if not state or any(
        t.is_floating_point()
        and (t.dtype != torch.float32 or not torch.isfinite(t).all().item())
        for t in state.values()
    ):
        raise ValueError("Invalid weights")
    model = Model()
    model.load_state_dict(state, strict=True)
    return (
        model.eval()
        .requires_grad_(False)
        .to(device=device, memory_format=torch.channels_last)
    )
