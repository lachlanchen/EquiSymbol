"""Find the glyphs that name the subject of a printed dictionary question.

Only the last step of an accepted subject needs its catalogue spelling.
The visual title and interval decisions have no access to that catalogue.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import string
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from . import shape_names

LETTERS = string.ascii_letters + "*-"
HAN = len(LETTERS)
OTHER = HAN + 1
CLASSES = OTHER + 1
HEIGHT, WIDTH = 96, 512
ROWS, COLS = HEIGHT // 4, WIDTH // 2
LIMIT = 128
SIZE_X, SIZE_Y = 4, 8


def field(image):
    """Preserve aspect, taking exactly two source pixels per axis for ordinary print."""
    if (
        not isinstance(image, Image.Image)
        or image.width * image.height > 32 << 20
        or min(image.size) < 8
    ):
        raise ValueError("Use an image of a short question")
    ink = 255 - np.asarray(shape_names.grey(image))
    scale = min(1.0, 2 * HEIGHT / image.height, 2 * WIDTH / image.width)
    w, h = max(2, round(image.width * scale)), max(2, round(image.height * scale))
    if scale < 1:
        ink = cv2.resize(ink, (w, h), interpolation=cv2.INTER_AREA)
    if w % 2 or h % 2:
        ink = np.pad(ink, ((0, h % 2), (0, w % 2)))
    view = cv2.resize(ink, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    a = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    a[: view.shape[0], : view.shape[1]] = view
    return a, (w / image.width, h / image.height)


def conv(c, d, stride=1, ks=3):
    return nn.Sequential(
        nn.Conv2d(c, d, ks, stride, ks // 2, bias=False), nn.BatchNorm2d(d), nn.SiLU()
    )


class Patch(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        return F.silu(x + self.block(x))


class Surround(nn.Module):
    """Local features in reading order. Padding never writes to a visible neighbour."""

    def __init__(self, width, dilation):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation),
            nn.SiLU(),
            nn.Conv1d(width, width, 1),
        )
        self.ln = nn.LayerNorm(width)

    def forward(self, x, mask):
        y = self.ln(x).masked_fill(~mask.unsqueeze(-1), 0.0)
        return x + self.f(y.transpose(1, 2)).transpose(1, 2)


class ReadAll(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.keys = nn.Linear(width, 3 * width)
        self.put = nn.Linear(width, width)

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = (
            self.keys(self.norm(x))
            .reshape(b, n, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        return x + self.put(y.transpose(1, 2).reshape(b, n, d))


def positions(indices, delta):
    return torch.stack(
        (
            (indices % COLS + 0.5 + delta[..., 0]) * SIZE_X,
            (indices // COLS + 0.5 + delta[..., 1]) * SIZE_Y,
        ),
        dim=-1,
    )


def neighbours(p, m):
    d = p[:, 1:] - p[:, :-1]
    s = m[:, 1:] & m[:, :-1]
    z = torch.cat([(d / 32).clamp(-1.75, 1.75), s.unsqueeze(-1)], -1) * s.unsqueeze(-1)
    return torch.cat([F.pad(z, (0, 0, 1, 0)), F.pad(z, (0, 0, 0, 1))], -1)


class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        self.optic = nn.Sequential(
            conv(2, 32, (2, 1), 5),
            conv(32, 64, 2),
            Patch(64),
            Patch(64),
            Patch(64),
            conv(64, 96),
            Patch(96),
        )
        self.det = nn.Conv2d(96, 3, 1)
        self.det.bias.detach()[0] = -3.0
        self.letter = nn.Sequential(
            nn.Linear(96, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, CLASSES)
        )
        self.inside = nn.Sequential(nn.Linear(96 + CLASSES + 6, 192), nn.LayerNorm(192))
        self.relate = nn.ModuleList(
            [
                Surround(192, 1),
                Surround(192, 1),
                Surround(192, 2),
                ReadAll(192),
                Surround(192, 3),
                Surround(192, 1),
                ReadAll(192),
                Surround(192, 1),
            ]
        )
        self.score = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 3))

    def see(self, raw):
        v = raw[:, None].float() * (1.0 / 255)
        env = (F.avg_pool2d(v.square(), 15, 1, 7) + 0.04).sqrt()
        f = self.optic(
            torch.cat([v, v / env], 1).contiguous(memory_format=torch.channels_last)
        )
        d = self.det(f).permute(0, 2, 3, 1).reshape(len(v), -1, 3).float()
        return f.permute(0, 2, 3, 1).reshape(len(v), -1, 96), d

    def read(self, f, d, ids, mask):
        vec = f.gather(1, ids.unsqueeze(-1).expand(-1, -1, f.shape[-1]))
        delta = d[:, :, 1:].gather(1, ids.unsqueeze(-1).expand(-1, -1, 2))
        coords = positions(ids, delta.detach())
        g = self.letter(vec).float()
        visual = torch.cat((vec, 4.0 * F.softmax(g, -1)), dim=-1)
        if self.training:
            # Hide individual observations from the role reader, never from the optical loss.
            visual = visual.masked_fill(
                torch.rand((*mask.shape, 1), device=vec.device) < 0.055, 0.0
            )
        u = self.inside(torch.cat([visual, neighbours(coords, mask)], dim=-1))
        for layer in self.relate:
            u = layer(u, mask)
        start, end, h = self.score(u).float().unbind(-1)
        return g, delta, start, end, 2 * torch.tanh(h / 2)

    def forward(self, raw, ids, mask):
        f, d = self.see(raw)
        return (d[:, :, 0], *self.read(f, d, ids, mask))


def factors(a, b, h):
    H = h.cumsum(-1)
    return a - F.pad(H[..., :-1], (1, 0)), b + H


def interval(a, b, h):
    """Linear-time exact search. Earlier end first, then earlier start, at a tie."""
    if not len(a) or len(a) != len(b) or len(a) != len(h):
        raise ValueError("Require a nonempty visible sequence")
    current = best = -math.inf
    total = 0.0
    for i, (x, y, z) in enumerate(zip(a, b, h, strict=True)):
        if not all(math.isfinite(u) for u in (x, y, z)):
            raise ValueError("Nonfinite proposal")
        if x - total > current:
            current, first = x - total, i
        total += z
        value = current + (y + total)
        if value > best:
            best, j, k = value, first, i
    return j, k, best


def find_sites(d):
    """Find neighbours before inferring the subject, without grid metadata."""
    if d.shape != (ROWS * COLS, 3) or not np.isfinite(d).all():
        raise ValueError("Invalid detection field")
    heat = d[:, 0].reshape(ROWS, COLS)
    best = cv2.dilate(heat, np.ones((3, 3), "uint8"))
    ids = np.flatnonzero((heat == best) & (heat > math.log(0.2 / 0.8)))
    order = ids[np.argsort(-d[ids, 0], kind="stable")]
    rows = []
    for idx in order[: 2 * LIMIT]:
        x = float((idx % COLS + 0.5 + d[idx, 1]) * SIZE_X)
        y = float((idx // COLS + 0.5 + d[idx, 2]) * SIZE_Y)
        if not any(abs(y - v) < 15 and abs(x - u) < 5.7 for u, v, _ in rows):
            rows.append((x, y, int(idx)))
    if len(rows) > LIMIT:
        return []
    # A line can tilt across a short print. Consecutive lines stay 44 px apart.
    lines = []
    for item in sorted(rows, key=lambda z: z[1]):
        if not lines or item[1] - lines[-1][0][1] > 25.0:
            lines.append([])
        lines[-1].append(item)
    return [t for line in lines for t in sorted(line)]


@dataclass(frozen=True)
class Opening:
    title: str | None
    reason: str
    selected: tuple
    centres: tuple
    ink: tuple
    match: dict | None = None


def resolve(image, sites, kinds, selected, alpha, scale):
    xscale, yscale = scale
    cells = [kinds[j] for j in selected]
    xy = tuple((sites[j][0] / xscale, sites[j][1] / yscale) for j in selected)
    args = (tuple(selected), xy, tuple(map(int, cells)))
    if not cells:
        return Opening(None, "empty", *args)
    if cells == [HAN]:
        mark = alpha.read(image, *xy[0])
        return Opening(
            mark.title, "han" if mark.title else "ambiguous", *args, asdict(mark)
        )
    if all(0 <= u < HAN for u in cells) and any(u < HAN - 2 for u in cells):
        return Opening("".join(LETTERS[u] for u in cells), "letters", *args)
    return Opening(None, "mixed", *args)


@torch.inference_mode()
def locate(model, image, alpha):
    raw, scale = field(image)
    device = next(model.parameters()).device
    f, d = model.see(torch.as_tensor(raw, device=device)[None])
    sites = find_sites(d[0].cpu().numpy())
    if not sites:
        return {
            k: Opening(None, "no_layout", (), (), ())
            for k in ("interval", "individual")
        }
    ids = torch.tensor([[i for _, _, i in sites]], device=device)
    g, _, a, b, h = model.read(f, d, ids, torch.ones_like(ids, dtype=torch.bool))
    kinds = g.argmax(-1)[0].tolist()
    left, right, _ = interval(a[0].tolist(), b[0].tolist(), h[0].tolist())
    selections = {
        "interval": list(range(left, right + 1)),
        "individual": [i for i, v in enumerate(h[0].tolist()) if v > 0],
    }
    return {
        k: resolve(image, sites, kinds, s, alpha, scale) for k, s in selections.items()
    }
