"""Read an entry and its adjacent field from the same visual address.

A point just inside the end of a heading emits two rectangles. The date
reader sees the second crop alone. The CTC branch sees the first crop or
a whole question, including any instruction. No book vocabulary is used.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from equisymbol.visual_dialogue.word_vision import conv, Block, level, simplex
from equisymbol.visual_dialogue import point_and_read, print_run

from . import pages

STEP = 4
OFFSET = 3
CENTER = (-92, -12, 3, 12, 14, -11, 39, 11)
SCALE = (64, 10, 6, 10, 12, 10, 16, 10)
STRIP = 320
LONG = 960
STAMP = 56
CODES = "0123456789OE"


class Lens(nn.Module):
    """Stride four at the output. Keep a lateral path for one-pixel shifts."""

    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(
            nn.PixelUnshuffle(2),
            conv(4, 24),
            level(24, 32, 1),
        )
        self.line = level(32, 48, 2)
        self.block = nn.Sequential(level(48, 80, 2), Block(80), Block(80))
        self.row = nn.Sequential(conv(128, 56), Block(56))
        self.end = nn.Sequential(conv(88, 48), Block(48), conv(48, 32))
        self.readout = nn.Conv2d(32, 13, 1)
        with torch.no_grad():
            self.readout.bias[[0, 10]] = -4.8

    @staticmethod
    def join(x, skip):
        return torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), skip), 1)

    def forward(self, x):
        x = x.float()[:, None] / 127.5
        a = self.edge(x.contiguous(memory_format=torch.channels_last))
        b = self.line(a)
        q = self.row(self.join(self.block(b), b))
        return self.readout(self.end(self.join(q, a))).float()


class Strip(nn.Module):
    """Joint letter features with bidirectional context and an explicit blank."""

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            conv(1, 32, 5, 2),
            level(32, 48, 1, (2, 1)),
            level(48, 64, 2),
            level(64, 96, 1, (2, 1)),
            level(96, 128, 1, (2, 1)),
        )
        self.track = nn.GRU(
            128, 112, num_layers=2, batch_first=True, bidirectional=True
        )
        self.frame = nn.Sequential(nn.Linear(128, 224, bias=False), nn.LayerNorm(224))
        self.study = nn.Sequential(nn.LayerNorm(224), nn.Linear(224, 26))
        self.register_buffer("matrix", simplex(27))

    def forward(self, x):
        x = x[:, None].float() / 127.5
        a = self.image(x.contiguous(memory_format=torch.channels_last))
        h = a.squeeze(2).transpose(1, 2).float().contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = self.frame(h) + 2 * self.track(h)[0]
            return F.linear(self.study(y), self.matrix)


class Date(nn.Module):
    """Two independent categorical predictions from an optically shared label."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            conv(1, 24),
            level(24, 32, 1),
            level(32, 48, 1),
            level(48, 64, 1),
            nn.AvgPool2d((4, 1)),
            nn.Flatten(),
            nn.Linear(64 * (STAMP // 8), 128),
            nn.SiLU(),
            nn.Linear(128, 2 * (len(CODES) - 1)),
        )
        self.register_buffer("matrix", simplex(len(CODES)))

    def forward(self, x):
        y = self.layers(
            (x[:, None].float() / 127.5).contiguous(memory_format=torch.channels_last)
        )
        return F.linear(y.view(len(x), 2, -1), self.matrix).float()


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.locate = Lens()
        self.word = Strip()
        self.date = Date()


def question(value):
    """Share the literal optical question across image, EQG, token and text inputs."""
    raw = pages.unwrap(value, 96)
    if isinstance(raw, Image.Image):
        return raw
    return pages.matte(print_run.proof(raw, width=1024, margin=0, leading=4)[0])


def query_strip(pic):
    sight = point_and_read.unroll(pic)
    ink = sight.ink
    if not sight.lines:
        raise ValueError("No line of print found")
    columns = np.flatnonzero(ink.max(0) > 76)
    if not len(columns):
        raise ValueError("No dark letters in this question")
    line = np.ascontiguousarray(ink[:, max(0, columns[0] - 5) : columns[-1] + 6])
    # Preserve the shape of a short term. Bound long sentences as a whole.
    if line.shape[1] <= STRIP * 1.7:
        width = STRIP
    else:
        width = LONG
    return centred(line, width)


def centred(line, width, *, enlarge=1.0):
    n = min(width - 8, max(1, round(line.shape[1] * enlarge)))
    if n != line.shape[1]:
        line = np.asarray(
            Image.fromarray(line).resize((n, 32), Image.Resampling.BILINEAR)
        )
    a = (width - n) // 2
    result = np.zeros((32, width), dtype=np.uint8)
    result[:, a : a + n] = line
    return result


def band(pic, code=False):
    """32 by W ink. Use the actual predicted rectangle, never expand into another heading."""
    gray = np.asarray(pic, dtype=np.uint8)
    if gray.ndim != 2 or min(gray.shape) < 1:
        raise ValueError("Need a nonempty single-channel field")
    width = STAMP if code else STRIP
    ink = 255 - gray
    y, x = np.nonzero(ink > 96)
    if not len(x):
        return np.zeros((32, width), np.uint8)
    tight = ink[y.min() : y.max() + 1, x.min() : x.max() + 1]
    n = (
        width - 8
        if code
        else min(width - 8, max(1, round(25 * tight.shape[1] / tight.shape[0])))
    )
    scaled = Image.fromarray(tight).resize((n, 25), Image.Resampling.BILINEAR)
    a = (width - n) // 2
    result = np.zeros((32, width), np.uint8)
    result[3:28, a : a + n] = np.asarray(scaled)
    return result


def grid(pic):
    gray = np.asarray(pic.convert("L"), np.uint8)
    h, w = gray.shape
    return np.pad(255 - gray, ((0, (-h) % 16), (0, (-w) % 16)))


def box(center, size, values):
    x, y = center
    w, h = size
    left, top, right, bottom = (np.rint(values) + (x, y, x, y)).astype(int)
    x1, y1, x2, y2 = max(0, left), max(0, top), min(w, right), min(h, bottom)
    if x2 - x1 >= 4 and y2 - y1 >= 4:
        return tuple(map(int, (x1, y1, x2, y2)))


@dataclass(frozen=True)
class Field:
    sheet: int
    head: tuple[int, int, int, int]
    tag: tuple[int, int, int, int] | None
    confidence: float
    linked: float

    def local(self):
        return self.sheet, self.head[1], self.head[0], self.head[3], self.head[2]


def overlap(a, b):
    x, y, r, s = a
    i, j, u, v = b
    both = max(0, min(r, u) - max(x, i)) * max(0, min(s, v) - max(y, j))
    return both / ((r - x) * (s - y) + (u - i) * (v - j) - both)


def starts(logits):
    first = logits[10].sigmoid()[None, None]
    peaks = (first == F.max_pool2d(first, 3, 1, 1)) & (first > 0.20)
    indices = torch.nonzero(peaks[0, 0])
    y, x = indices.T
    confidence = first[0, 0, y, x].cpu().numpy()
    select = np.argsort(-confidence, kind="stable")[:200]
    offset = logits[11:13, y, x].T.cpu().numpy()
    xy = STEP * (indices.flip(1).cpu().numpy() + 0.5 + offset)
    xy[:, 0] -= OFFSET
    return xy[select], confidence[select]


def refine(word, beginnings):
    if not word or not len(beginnings[0]):
        return word
    left, top, right, bottom = word
    candidates, confidence = beginnings
    dx = (candidates[:, 0] - left) / max(28, (right - left) * 0.45)
    dy = (candidates[:, 1] - (top + bottom) / 2) / max(4, (bottom - top) * 0.25)
    scores = confidence * np.exp(-0.5 * (dx * dx + dy * dy))
    idx = scores.argmax()
    value = round(float(candidates[idx, 0]))
    if (
        scores[idx] > 0.17
        and abs(dx[idx]) < 1.55
        and abs(dy[idx]) < 1.5
        and 0 <= value <= right - 6
    ):
        return value, top, right, bottom
    return word


def interpret(logits, size, page, cap=40, minimum=0.05):
    w, h = size
    if logits.shape != (13, ((h + 15) // 16) * 4, ((w + 15) // 16) * 4):
        raise ValueError("Grid disagrees with the page")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite detector response")
    beginnings = starts(logits)
    scores = logits[0].sigmoid()[None, None]
    local = scores == F.max_pool2d(scores, (3, 7), 1, (1, 3))
    best = (scores * local)[0, 0]
    # Bring only the peaks to the host. Stable sorting breaks ties in raster order.
    idx = torch.nonzero(best >= minimum)
    if not len(idx):
        idx = torch.stack(torch.unravel_index(best.argmax(), best.shape))[None]
    y, x = idx.T
    prob = best[y, x].cpu().numpy()
    tags = logits[1, y, x].sigmoid().cpu().numpy()
    pred = logits[2:10, y, x].T.cpu().numpy() * SCALE + CENTER
    xy = idx.flip(1).cpu().numpy() * STEP + STEP // 2
    result = []
    for i in np.argsort(-prob, kind="stable")[: max(200, cap * 4)]:
        center = xy[i]
        word = refine(box(center, size, pred[i, :4]), beginnings)
        if word is None or any(overlap(word, q.head) > 0.42 for q in result):
            continue
        num = box(center, size, pred[i, 4:]) if tags[i] >= 0.5 else None
        result.append(Field(page, word, num, float(prob[i]), float(tags[i])))
        if len(result) == cap:
            break
    return result
