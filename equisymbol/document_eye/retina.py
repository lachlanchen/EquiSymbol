"""Luminance in, coordinates and visual directions out.

Coordinates use the edges of the original picture as the unit grid. A point
(x, y) denotes continuous pixels from the top left. No character input.
"""

from typing import NamedTuple
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from equisymbol.ink_span import eye

STRIDE = 4
MAXIMUM = 8192
BLOCK = 640
MARGIN = 48


class Centres(nn.Module):
    """A localizer with short and long receptive fields at the same stride."""

    def __init__(self):
        super().__init__()
        step = eye.stage
        self.stem = nn.Sequential(
            step(2, 32, 2), step(32, 32), step(32, 64, 2), step(64, 64)
        )
        self.fine = nn.Sequential(step(64, 64), step(64, 64))
        self.coarse = nn.Sequential(
            step(64, 96, 2), step(96, 96), step(96, 96), step(96, 64)
        )
        self.fuse = nn.Sequential(step(128, 80), step(80, 64), nn.Conv2d(64, 5, 1))
        nn.init.constant_(self.fuse[-1].bias, -0.0)
        with torch.no_grad():
            self.fuse[-1].bias[0] = -3.0

    def forward(self, image):
        if image.ndim != 3 or image.size(1) % 8 or image.size(2) % 8:
            raise ValueError("Use a batch of grey pictures in multiples of eight")
        x = image[:, None].float() / 255
        contrast = x - F.avg_pool2d(x, 13, stride=1, padding=6, count_include_pad=False)
        z = torch.cat((2 * x - 1, contrast * 3), dim=1).contiguous(
            memory_format=torch.channels_last
        )
        base = self.stem(z)
        local = self.fine(base) + base
        wide = F.interpolate(self.coarse(local), scale_factor=2, mode="nearest")
        return self.fuse(torch.cat((local, wide), dim=1)).permute(0, 2, 3, 1).float()


def factors(centres, wh):
    """Undo the log size parameterization with finite physical size limits."""
    return torch.cat(
        (centres * STRIDE, (16 * torch.exp(wh.clamp(-2.1, 2.2))).clamp(2, 140)), dim=-1
    )


def sample(image, box, owner=None, jitter=False):
    """Read the same original site for short and full page sources.

    Bilinear sampling over a shared page or a bank of patches avoids ever
    expanding one copy of the page per detected site.
    """
    if image.ndim not in (2, 3) or box.ndim != 2 or box.size(1) != 4:
        raise ValueError("Expected luminance and an N by 4 array of sites")
    h, w = image.shape[-2:]
    device = image.device
    if image.ndim == 3 and (owner is None or owner.shape != (len(box),)):
        raise ValueError("Expected one patch address per centre")
    c = box[:, :2].float()
    span = box[:, 2:].float().clamp_min(1)
    if jitter:
        c = c + (0.24 * torch.rand_like(span) - 0.12) * span
        span = span * (0.84 + 0.32 * torch.rand_like(span))
    # Keep thin characters thin, allowing the vertical extent to supply
    # some of the horizontal context. Exclude most adjacent-line ink.
    u = torch.maximum(span[:, 0:1] * 1.21, span[:, 1:2] * 0.77)
    v = span[:, 1:2] * 1.20
    offsets = ((torch.arange(32, device=device) + 0.5) / 32 - 0.5)[None, :]
    x = (c[:, 0:1] + u * offsets - 0.5).clamp(0, w - 1)
    y = (c[:, 1:2] + v * offsets - 0.5).clamp(0, h - 1)
    left = x.floor().long()
    top = y.floor().long()
    wx = x[:, None, :] - left[:, None, :]
    wy = y[:, :, None] - top[:, :, None]
    right = (left + 1).clamp_max(w - 1)
    bottom = (top + 1).clamp_max(h - 1)
    a = image.reshape(-1)
    delta = 0 if image.ndim == 2 else owner.long()[:, None] * h

    def bilinear(i):
        row = (i + delta)[:, :, None] * w
        return torch.lerp(
            a[row + left[:, None, :]].float(), a[row + right[:, None, :]].float(), wx
        )

    return torch.lerp(bilinear(top), bilinear(bottom), wy)


def normalize(gray):
    """Estimate polarity using the two-dimensional surround, with bounded gain."""
    avg = gray.mean((1, 2), keepdim=True)
    lo = gray.amin((1, 2), keepdim=True)
    hi = gray.amax((1, 2), keepdim=True)
    white = avg > 0.5 * (lo + hi)
    return (torch.where(white, hi - gray, gray - lo) / (hi - lo).clamp_min(44)).clamp(
        0, 1
    )


class Fovea(nn.Module):
    def __init__(self, basis):
        super().__init__()
        shared = eye.Eye(basis.size(0))
        self.trunk = shared.trunk
        self.point = shared.point
        self.residual = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(160 * 8, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Linear(384, eye.DIM, bias=False),
        )
        self.register_buffer("bank", F.normalize(basis.detach().clone().float()))

    def inherit(self, state):
        self.trunk.load_state_dict(state.trunk.state_dict())
        self.point.load_state_dict(state.point.state_dict())

    def forward(self, gray):
        x = normalize(gray.float())[:, None].contiguous(
            memory_format=torch.channels_last
        )
        stem = self.trunk(x).squeeze(2)
        central = self.point(stem)[:, :, 3:5].mean(-1)
        feature = central + self.residual(stem)
        return F.normalize(feature.float(), dim=-1)

    def logits(self, gray):
        return eye.TEMPERATURE * (self(gray) @ self.bank.T).float()


class Sites(NamedTuple):
    xywh: np.ndarray
    confidence: np.ndarray

    def subset(self, idx):
        return Sites(self.xywh[idx], self.confidence[idx])

    def ordered(self, threshold):
        if not np.isfinite(threshold):
            raise ValueError("Non-finite threshold")
        idx = np.flatnonzero(self.confidence >= threshold)
        if len(idx) > MAXIMUM:
            idx = idx[np.argsort(-self.confidence[idx], kind="stable")[:MAXIMUM]]
        return self.subset(idx[order(self.xywh[idx])])


def order(xywh):
    """Collect compatible horizontal baselines before reading left to right."""
    if len(xywh) == 0:
        return np.zeros(0, dtype=np.int64)
    x, y, w, h = xywh.astype(np.float64).T
    order = np.lexsort((x, y))
    rows = []
    for i in order.tolist():
        best = None
        distance = np.inf
        for j in range(len(rows) - 1, max(-1, len(rows) - 5), -1):
            ym, hm, group = rows[j]
            scale = max(3, 0.43 * min(hm, h[i]) + 0.06 * max(hm, h[i]))
            dy = abs(y[i] - ym)
            if dy <= scale and dy / scale < distance:
                best = j
                distance = dy / scale
        if best is None:
            rows.append([y[i], h[i], [i]])
        else:
            ym, hm, group = rows[best]
            group.append(i)
            rows[best][0] = ym + (y[i] - ym) / len(group)
            rows[best][1] = hm + (h[i] - hm) / len(group)
    rows.sort(key=lambda line: line[0])
    return np.asarray(
        [i for _, _, line in rows for i in sorted(line, key=lambda j: (x[j], y[j], j))],
        dtype=np.int64,
    )


def frames(xywh, size):
    """Integer crop boxes. Use no binarization or synthesized ink for output."""
    w, h = size
    center = xywh[:, :2]
    margin = 0.5 * xywh[:, 2:]
    lo = np.floor(center - margin).astype(np.int64).clip([0, 0], [w - 1, h - 1])
    hi = np.ceil(center + margin).astype(np.int64).clip([1, 1], [w, h])
    return np.column_stack((lo, np.maximum(lo + 1, hi)))


def pixels(photo, xywh):
    if not isinstance(photo, Image.Image):
        raise TypeError("Expected a decoded image")
    rgb = photo.convert("RGB") if photo.mode != "RGB" else photo
    return [rgb.crop(tuple(area)) for area in frames(xywh, photo.size)]


@torch.inference_mode()
def locate(net, gray, threshold=0.10, block=BLOCK, n_batch=None):
    """Place centres in the disjoint interiors of overlapping visual blocks."""
    if gray.ndim != 2 or block % 8 or block < 32 or not 0 < threshold < 1:
        raise ValueError("Invalid detector input")
    if not n_batch:
        n_batch = 12 if gray.is_cuda else 2
    h, w = gray.shape
    margin = MARGIN
    padded = F.pad(
        gray, (margin, margin + (-w) % block, margin, margin + (-h) % block), value=255
    )
    size = block + 2 * margin
    views = padded.unfold(0, size, block).unfold(1, size, block)
    count = views.shape[0] * views.shape[1]
    # Flatten in row-major order only in the small address array.
    coords = torch.arange(count, device=gray.device)
    all_boxes = []
    for p in range(0, count, n_batch):
        ii = coords[p : p + n_batch]
        by, bx = ii // views.shape[1], ii % views.shape[1]
        batch = views[by, bx]
        z = net(batch)
        prob = z[..., 0].sigmoid()
        maxima = prob == F.max_pool2d(prob[:, None], 3, 1, 1)[:, 0]
        m = margin // STRIDE
        keep = (maxima & (prob >= threshold))[:, m:-m, m:-m]
        segment, j, i = keep.nonzero(as_tuple=True)
        xx = i * STRIDE + block * bx[segment]
        yy = j * STRIDE + block * by[segment]
        local = z[segment, j + m, i + m]
        delta = local[:, 1:3].clamp(-0.5, 0.5)
        center = (torch.stack((xx, yy), dim=1) / STRIDE + 0.5) + delta
        shapes = factors(center, local[:, 3:5])
        all_boxes.append(torch.cat((shapes, local[:, 0:1].sigmoid()), 1))
    data = torch.cat(all_boxes, 0).cpu().numpy()
    if not np.isfinite(data).all():
        raise ArithmeticError("Non-finite visual output")
    valid = (data[:, 0] < w) & (data[:, 1] < h)
    return Sites(data[valid, :4], data[valid, 4])


@torch.inference_mode()
def inspect(net, gray, boxes, batch=768, top=5):
    """Read visual energy and addresses. Return no lexical labels."""
    values = []
    indices = []
    boxes = torch.as_tensor(boxes, dtype=torch.float32, device=gray.device)
    for part in boxes.split(batch):
        if len(part) == 0:
            continue
        scores = net.logits(sample(gray, part))
        # Stable ties retain fixed order of the earlier physical columns.
        idx = scores.argsort(dim=1, descending=True, stable=True)[:, :top]
        indices.append(idx)
        values.append(scores.gather(1, idx))
    if not values:
        return np.empty((0, top), np.float32), np.empty((0, top), np.int32)
    return torch.cat(values).cpu().numpy(), torch.cat(indices).int().cpu().numpy()
