"""Matched curriculum with a shared writing instrument over a whole line."""

import numpy as np
import torch
from torch.nn import functional as F

from equisymbol import line_encoder as enc
from research.writing_hands import learn as previous
from . import pens, study as s
from .study import c

B, PERIOD, TOTAL, f = previous.B, previous.PERIOD, previous.TOTAL, previous.f
rate = previous.rate
restore = previous.restore


def bindings(pin):
    return [
        *previous.bindings(s.DRAWINGS_INK),
        *pens.files(),
        s.R / "learn.py",
        c.check(s.path("pens"), pin),
    ]


def pen(tiles, x, y):
    """Each glyph is its own domain for the two one-dimensional operations."""
    # The mark index is a channel. Padding must never borrow ink from its neighbour.
    for weight, k, p in [(x, (1, 3), (0, 1)), (y, (3, 1), (1, 0))]:
        high = F.max_pool2d(tiles, k, 1, p)
        low = -F.max_pool2d(-tiles, k, 1, p)
        z = weight.reshape(-1, 1, 1, 1)
        tiles = torch.lerp(tiles, torch.where(z >= 0, high, low), z.abs())
    return tiles


def coordinate(n, count, step, device):
    """Separate advance from width. Use the same sampling geometry for both views."""
    rng = torch.Generator(device=device).manual_seed(s.SEED + step * 41)
    h, w, slant, offset, bearing, wx, wy, gain, blur = torch.rand(
        9, n, 1, 1, device=device, generator=rng
    ).unbind()
    height = 20 + 12 * h
    width = (height * count * (0.66 + 0.45 * w)).clamp(384, 740)
    y = (
        2
        * (
            (torch.arange(32, device=device)[None, :, None] + 0.5)
            - 16.0
            + (offset - 0.5) * 2.0
        )
        / height
    )
    # Unskewed endpoints lie in [8,748]. The maximum skew is four pixels within a line.
    advance = (
        (
            (torch.arange(768, device=device)[None, None, :] + 0.5)
            - 8
            + 8 * (slant - 0.5) * y
        )
        * count
        / width
    )
    index = advance.floor()
    local = advance - index - 0.5
    fill = 0.74 + 0.26 * bearing
    x = (index + 0.5 + local / fill) * 2 / count - 1
    valid = local.abs() <= 0.5 * fill
    coords = torch.stack((x, y.expand_as(x)), dim=-1)
    return (
        coords,
        valid,
        width,
        1.16 * wx - 0.25,
        0.93 * wy - 0.25,
        0.78 + 0.5 * gain,
        0.45 * blur.square(),
        rng,
    )


def compose(basic, marks, step):
    n, count, size, _ = basic.shape
    assert size == pens.SIDE and count == 24 and basic.shape == marks.shape
    dev = basic.device
    coords, valid, width, wx, wy, gain, blur, rng = coordinate(n, count, step, dev)
    out = pen(marks.float(), wx, wy)
    views = (
        torch.stack([basic.float(), out], dim=1)
        .transpose(-3, -2)
        .reshape(n, 2, size, count * size)
    )
    images = F.grid_sample(views, coords, mode="bilinear", align_corners=False)
    images = images * valid[:, None]
    softened = F.avg_pool2d(images, 3, 1, 1)
    pixels = (
        ((images + (softened - images) * blur[:, None]) * gain[:, None])
        .round()
        .clamp_(0, 255)
        .byte()
    )
    frames = torch.arange(768 // enc.STRIDE, device=dev)[None, :]
    valid_frame = (frames >= 2) & (frames < ((8 + width[:, 0]) / enc.STRIDE))
    occluded = enc.positions(valid_frame[:, :, None], step, rng) & valid_frame
    backup = valid_frame & ((frames - (4 + step % 85)).abs() < 6)
    occluded = torch.where(occluded.any(dim=1, keepdim=True), occluded, backup)
    return pixels[:, 0].contiguous(), pixels[:, 1].contiguous(), occluded


def draw(plain, styles, bank, printed, choices, i):
    """Keep the first quarter identical, including random geometry and masks."""
    assert plain.shape == styles.shape == (48, 24)
    original = previous.compose(plain, styles, bank, i)
    prior = bank[plain[12:]]
    mixed = torch.cat([bank[styles[12:24]], printed[choices[:, None], plain[24:]]], 0)
    variant = compose(prior, mixed, i)
    return tuple(torch.cat([original[j][:12], variant[j]], 0) for j in range(3))


class Course(previous.Course):
    def __init__(self, pin):
        super().__init__(s.DRAWINGS_INK)
        data = s.read("pens", pin)
        assert (
            self.trace == data["course"]
            and self.data["files"][f.m.GRID] == data["grid"]
        )
        self.printed = (
            torch.from_numpy(np.fromfile(s.file(data, pens.TILES), "u1"))
            .view(pens.FACES, pens.N, pens.SIDE, pens.SIDE)
            .cuda()
        )
        self.choices = (
            torch.from_numpy(np.fromfile(s.file(data, pens.CHOSEN), "u1"))
            .long()
            .view(TOTAL, 24)
            .cuda()
        )

    def batch(self, i):
        j = i - 1
        ids = self.sequence[j]
        rows = ids[48:] - f.m.N
        plain, other, hide = draw(
            self.plain[rows],
            self.styled[j // PERIOD, rows],
            self.atlas,
            self.printed,
            self.choices[j],
            i,
        )
        return self.x[ids[:48]], plain, other, hide, self.y[self.order[j]]


class Learn(previous.Learn):
    def __init__(self, arm):
        if arm not in s.ARMS:
            raise KeyError(arm)
        super().__init__({"pressure": "hands", "predict": "predict"}[arm])
