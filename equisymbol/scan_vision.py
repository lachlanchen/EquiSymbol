"""From an uncut scan to physical locations and a sequence of pictured glyphs.

The coarse detector reads a full page. The word camera scores the high-resolution
samples against a fixed pictured alphabet. Alignment runs locate each choice on
the original scan. Spelling is a separate operation on committed glyphs.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import scan_pixels as px


def conv(inp, out, kernel, stride=1, groups=1):
    pads = kernel // 2 if isinstance(kernel, int) else tuple(j // 2 for j in kernel)
    return nn.Sequential(
        nn.Conv2d(inp, out, kernel, stride, pads, groups=groups, bias=False),
        nn.BatchNorm2d(out),
        nn.SiLU(),
    )


def local(inp, out, kernel=(3, 5), stride=1):
    return nn.Sequential(conv(inp, inp, kernel, stride, groups=inp), conv(inp, out, 1))


class Detector(nn.Module):
    """Downsample once without discarding any pixels. Fuse a coarse and fine view."""

    def __init__(self):
        super().__init__()
        self.near = nn.Sequential(nn.PixelUnshuffle(2), conv(4, 16, 3, 2), conv(16, 24, 3))
        self.far = nn.Sequential(local(24, 32, 3, 2), local(32, 48), local(48, 48))
        self.merge = nn.Sequential(
            conv(24 + 48, 32, 1), local(32, 32), local(32, 32, (1, 9)), nn.Conv2d(32, 5, 1)
        )
        with torch.no_grad():
            self.merge[-1].bias.copy_(torch.tensor([-2.0, 0.9, 0.1, 0.9, 0.1]))
        if self.size() > 17500:
            raise ArithmeticError("Page weights exceeded")

    def size(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, image):
        """Return log-odds of a word center and four distances in grid units."""
        if image.ndim != 3 or any((d % 8 or d < 8) for d in image.shape[1:]):
            raise ValueError("Supply whole batches of images with side lengths divisible by eight")
        near = self.near(image[:, None])
        far = F.interpolate(self.far(near), scale_factor=2, mode="nearest")
        z = self.merge(torch.cat([near, far], 1)).float()
        return z[:, 0], z[:, 1:].clamp(-5, 6).exp()


def decode(heat, extents, threshold=0.45, overlap=0.32):
    """Suppress duplicate votes. Every high-scoring cell participates."""
    from torchvision.ops import nms

    if (
        heat.ndim != 2
        or extents.shape != (4, *heat.shape)
        or heat.device != extents.device
        or not (0 < threshold < 1 and 0 < overlap < 1)
    ):
        raise ValueError("Require one scan and four maps")
    if not (heat.isfinite().all() & extents.isfinite().all() & (extents > 0).all()):
        raise ArithmeticError("Invalid detector state")
    scores = heat.float().sigmoid()
    y, x = (scores >= threshold).nonzero(as_tuple=True)
    if len(x) > 32768:
        raise OverflowError("Too many positive cells on this scan")
    left, top, right, bottom = extents[:, y, x]
    b = (
        (torch.stack((x + 0.5 - left, y + 0.5 - top, x + 0.5 + right, y + 0.5 + bottom), 1) * px.STEP)
        .float()
        .cpu()
    )
    evidence = scores[y, x].cpu()
    keep = nms(b, evidence, overlap)
    return b[keep].numpy(), evidence[keep].numpy()


def reading_order(boxes):
    """Cluster horizontal baselines globally, then follow each row from the left.

    A change of word content at fixed geometry cannot affect this order.
    """
    box = np.asarray(boxes, dtype=np.float64)
    if (
        box.ndim != 2
        or box.shape[1] != 4
        or not np.isfinite(box).all()
        or (box[:, 2:] <= box[:, :2]).any()
    ):
        raise ValueError("Need visible word rectangles")
    y = (box[:, 1] + box[:, 3]) * 0.5
    heights = box[:, 3] - box[:, 1]
    lines = []
    total = 0.0
    typical = 0.0
    for ix in np.lexsort((box[:, 0], y)):
        if not lines or y[ix] - total / len(lines[-1]) > 0.47 * min(
            heights[ix], typical / len(lines[-1])
        ):
            lines.append([])
            total = typical = 0.0
        lines[-1].append(ix)
        total += y[ix]
        typical += heights[ix]
    order = []
    line = []
    for j, members in enumerate(lines):
        order.extend(sorted(members, key=lambda i: (box[i, 0], box[i, 1], i)))
        line.extend([j] * len(members))
    return np.array(order, dtype=np.int32), np.array(line, dtype=np.int32)


def probabilities(net, fields, choices):
    """CTC blank or ink. The conditional nonblank law compares physical directions."""
    heat, z = net(fields)
    confidence = heat[..., 0].float()
    keys = net.key(z)
    direction = (keys @ choices.T).float() * net.scale()
    # Separate presence from identity. This avoids a normalization factor that
    # would depend on the number of marks enrolled in a reference bank.
    return F.log_softmax(
        torch.stack((-confidence, torch.zeros_like(confidence)), -1), dim=-1
    ), F.log_softmax(direction, -1)


def law(net, fields, choices):
    fg, visible = probabilities(net, fields, choices)
    return torch.cat((fg[..., :1], fg[..., 1:] + visible), -1)


def read_runs(paths):
    """CTC collapse. Retain the full range of steps before a blank or a new shape."""
    original = np.asarray(paths)
    if (
        original.ndim != 2
        or original.shape[1] != px.SLOTS
        or original.dtype.kind not in "iu"
        or ((original < 0) | (original > len(px.ALPHABET))).any()
    ):
        raise ValueError("Expected a path of visual addresses per word")
    array = original.astype(np.int32, copy=False)
    first = np.ones_like(array, dtype=bool)
    first[:, 1:] = array[:, 1:] != array[:, :-1]
    i, j = np.nonzero(first)
    ends = np.where(np.r_[i[1:] != i[:-1], True], px.SLOTS, np.roll(j, -1))
    if not len(i):
        return np.empty((0, 4), np.int32)
    keep = array[i, j] > 0
    return np.stack([i, j, ends, array[i, j]], 1)[keep].astype(np.int32)


def centers(box, starts, ends):
    """Partition the source rectangle once. Endpoints retain the full original ink."""
    left, top, right, bottom = map(int, box)
    centers = (np.asarray(starts) + np.asarray(ends) - px.PAD) * (
        (right - left) / px.resize(left, top, right, bottom)
    )
    x = np.r_[0, (centers[:-1] + centers[1:]) * 0.5, right - left].round().astype(int)
    lo = x[:-1].clip(0, right - left - 1) + left
    hi = np.maximum(lo + 1, x[1:].clip(0, right - left) + left)
    return np.stack([lo, np.full_like(lo, top), hi, np.full_like(lo, bottom)], 1)


@dataclass(frozen=True)
class Words:
    """Original rectangles, in reading order. Zero-class words remain inspectable."""

    boxes: np.ndarray
    lines: np.ndarray
    scores: np.ndarray
    runs: np.ndarray
    probabilities: np.ndarray

    def __post_init__(self):
        n = len(self.boxes)
        if (
            self.boxes.shape != (n, 4)
            or self.lines.shape != (n,)
            or self.scores.shape != (n,)
            or self.runs.shape != (len(self.probabilities), 4)
            or self.probabilities.ndim != 1
        ):
            raise ValueError("Incomplete optical record")
        for probs in (self.scores, self.probabilities):
            if not (np.isfinite(probs) & (probs >= 0) & (probs <= 1)).all():
                raise ValueError("Invalid frame probability")
        if len(self.runs):
            ix, s, e, g = self.runs.T
            if (
                (np.diff(ix) < 0).any()
                or ix[0] < 0
                or ix[-1] >= n
                or ((s < 0) | (e <= s) | (e > px.SLOTS) | (g <= 0) | (g > len(px.ALPHABET))).any()
            ):
                raise ValueError("Broken CTC alignment")

    @cached_property
    def boundaries(self):
        return np.pad(np.cumsum(np.bincount(self.runs[:, 0], minlength=len(self.boxes))), [1, 0])

    def at(self, index):
        return self.runs[self.boundaries[index] : self.boundaries[index + 1]]

    @cached_property
    def locations(self):
        result = np.zeros((len(self.runs), 4), np.int32)
        for i, (a, b) in enumerate(zip(self.boundaries[:-1], self.boundaries[1:])):
            if a < b:
                result[a:b] = centers(self.boxes[i], self.runs[a:b, 1], self.runs[a:b, 2])
        return result


def identify(logprobs):
    """Return the nonblank runs and the largest frame probability within each run."""
    values, sequence = logprobs.max(-1)
    sequence = sequence.cpu().numpy()
    values = values.float().exp().cpu().numpy()
    if not np.isfinite(values).all():
        raise ArithmeticError("Invalid optical prediction")
    batch = read_runs(sequence)
    idx = np.flatnonzero(np.pad(np.diff(sequence, axis=1) != 0, ((0, 0), (1, 0)), constant_values=True))
    if not len(idx):
        return batch, np.empty(0, np.float32)
    scores = np.maximum.reduceat(values.reshape(-1), idx)
    return batch, scores[sequence.reshape(-1)[idx] != 0]


@torch.inference_mode()
def scan(detector, camera, choices, ink, batch=512, threshold=0.45):
    """A single scan enters as ink. No external proposals or recognition results."""
    if detector.training or camera.training or not 1 <= batch <= 1024:
        raise ValueError("Use frozen networks")
    device = next(camera.parameters()).device
    image = torch.from_numpy(px.view(ink)).to(device).float() / 255
    heat, extents = detector(image[None])
    proposed, scores = decode(heat[0], extents[0], threshold=threshold)
    boxes, keep = px.restore(ink, proposed)
    order, lines = reading_order(boxes[keep])
    boxes, scores = boxes[keep][order], scores[keep][order]
    evidence = [np.empty((0, 4), dtype=np.int32)]
    confidence = [np.empty(0, dtype=np.float32)]
    for pos in range(0, len(boxes), batch):
        crops = px.bands(ink, boxes[pos : pos + batch])
        bands = torch.from_numpy(crops).to(device).float() / 255
        z = law(camera, bands, choices)
        runs, prob = identify(z)
        runs[:, 0] += pos
        evidence.append(runs)
        confidence.append(prob)
    return Words(boxes, lines, scores, np.concatenate(evidence), np.concatenate(confidence))
