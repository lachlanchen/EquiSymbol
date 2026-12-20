"""A directional visual pointer over captioned glyphs.

No stage names, date inventory or subject string enters either network.
Rows have two learned quantities. One controls whether to emit the original,
the other determines the conditional distribution over remaining originals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from radial.stream_folio import Glyph
from . import fovea as f, subject

DIRECTIONS = ("other", "forward", "reverse")
ROW_SHAPE = (32, 192)


class Caption(nn.Module):
    """Independent scoring. Row height, payload, row index and neighbouring text stay outside."""

    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(
            f.stage(1, 16, 2),
            f.Block(16),
            f.stage(16, 32, 2),
            f.Block(32),
            f.stage(32, 48, 2),
            f.Block(48),
            nn.AdaptiveAvgPool2d((1, 6)),
            nn.Flatten(),
            nn.Linear(288, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, *ROW_SHAPE):
            raise ValueError("Wrong caption strip")
        return self.read(x).float()


def labels(page, rectangles):
    """Take a fixed aperture beside each physical row, then halve the sampling rate."""
    if (
        not isinstance(page, Image.Image)
        or page.width != 1192
        or not 1 <= len(rectangles) <= 9
    ):
        raise ValueError("Expected a rendered book table")
    crops = []
    prev = 0
    for x, y, x1, y1 in rectangles:
        mid = (y + y1) // 2
        if not (
            484 == x < x1 <= page.width
            and prev <= y < y1 <= page.height
            and mid - 32 >= 0
            and mid + 32 <= page.height
        ):
            raise ValueError("Broken optical alignment")
        prev = y1
        crops.append(
            255
            - np.asarray(
                page.crop((72, mid - 32, 456, mid + 32)).convert("L").reduce(2)
            )
        )
    return np.stack(crops)


def sequence_loss(masses, trace, reverse, visible=None):
    """Negative joint log probability of the selected set and its ordered emission.

    trace contains 1-based target addresses followed by zero padding. reverse
    records which signed query is being answered. The emission score on the
    caller's negative examples is the cost of excluding every printed row.
    """
    n, k, _ = masses.shape
    if (
        trace.ndim != 2
        or len(trace) != n
        or not 0 < trace.shape[1] <= k
        or reverse.shape != (n,)
    ):
        raise ValueError("Broken conditional schedule")
    b, u = masses.float().unbind(-1)
    selected = F.one_hot(trace.long(), k + 1)[:, :, 1:].sum(1).float()
    cost = F.binary_cross_entropy_with_logits(b, selected, reduction="none")
    membership = (cost if visible is None else cost * visible).sum(1)
    sign = (1 - 2 * reverse.float()).unsqueeze(1)
    utility = F.pad(sign * u, (1, 0)).gather(1, trace.long())
    valid = trace != 0
    # A finite sentinel keeps both the empty product and its derivative defined.
    utility = utility.masked_fill(~valid, -1e6)
    remaining = torch.logcumsumexp(utility.flip(1), 1).flip(1)
    choices = (remaining - utility).masked_fill(~valid, 0).sum(1)
    total = membership + choices
    return total.mean(), membership.detach().mean(), choices.detach().mean()


class Direction(f.PointNet):
    """A shared optical encoder for spatial pointing and reading the requested direction."""

    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(f.Block(80), f.Block(80, 2), nn.Conv2d(80, 64, 1))
        self.intent = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 3))

    def forward(self, pixels, wh):
        if pixels.ndim != 4 or pixels.shape[1] != 1 or wh.shape != (len(pixels), 2):
            raise ValueError("Expected one size per photograph")
        fine = self.strokes(pixels)
        coarse = self.lines(fine)
        x = self.vote(coarse).float().flatten(2)
        valid = mask(coarse, wh, 16).flatten(1)[:, None, :]
        mean = (x * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        peak = x.masked_fill(~valid, -1e4).amax(-1)
        command = self.intent(torch.cat([mean, peak], 1)).float()
        # Identical coordinates and refusal event to the pretrained pointer.
        merged = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
        z = self.merge(torch.cat((fine, merged), 1)).float()
        active = mask(z, wh, 8)
        logits = F.pad(z[:, 0].masked_fill(~active, float("-inf")).flatten(1), (0, 1))
        y = torch.arange(z.shape[2], device=z.device) * 8
        x0 = torch.arange(z.shape[3], device=z.device) * 8
        xy = torch.stack(torch.meshgrid(x0, y, indexing="xy"), -1) + 4
        centres = xy + 8 * z[:, 1:].permute(0, 2, 3, 1).tanh()
        return logits, centres.flatten(1, 2), command


def mask(z, wh, step):
    x = torch.arange(z.shape[-1], device=z.device) * step
    y = torch.arange(z.shape[-2], device=z.device) * step
    return (x[None, None, :] < wh[:, 0, None, None]) & (
        y[None, :, None] < wh[:, 1, None, None]
    )


@dataclass(frozen=True)
class Question:
    point: subject.Point
    probabilities: tuple

    @property
    def name(self):
        return self.point.match.title if self.point.match is not None else None

    @property
    def task(self):
        return DIRECTIONS[int(np.argmax(self.probabilities))]

    @property
    def reverse(self):
        # Explicit history calls condition on one of the two directions.
        return self.probabilities[2] > self.probabilities[1]

    def record(self):
        return dict(
            point=self.point.record(),
            title=self.name,
            probabilities=self.probabilities,
            task=self.task,
            reverse=self.reverse,
        )


@torch.inference_mode()
def examine(network, image, alphabet, *, identify=True):
    if network.training:
        raise ValueError("Put the question reader in evaluation mode")
    device = next(network.parameters()).device
    x, wh = f.grid([image])
    z, centres, route = network(x.to(device, dtype=torch.float32) / 255, wh.to(device))
    probs = route.softmax(-1)[0].tolist()
    (w,) = f.decode(z, centres)
    if not all(math.isfinite(i) for i in [*probs, *asdict(w).values()]):
        raise ArithmeticError("Nonfinite visual decision")
    box, crop = f.extract(image, w.x, w.y) if w.accepted else (None, None)
    title = alphabet.read(image, w.x, w.y) if crop is not None and identify else None
    return Question(subject.Point(w, box, crop, title), tuple(probs))


@dataclass(frozen=True)
class Sheet:
    labels: tuple
    originals: tuple
    values: tuple

    def __post_init__(self):
        if not 1 <= len(self.labels) <= 9 or not len(self.labels) == len(
            self.originals
        ) == len(self.values):
            raise ValueError("Unaligned page")
        if not all(math.isfinite(y) for x in self.values for y in x):
            raise ValueError("Invalid visual scores")

    def order(self, reverse, multiset=None):
        marks = (
            [i + 1 for i, (b, _) in enumerate(self.values) if b > 0.0]
            if multiset is None
            else list(multiset)
        )
        if any(
            isinstance(i, bool)
            or not isinstance(i, int)
            or not 1 <= i <= len(self.values)
            for i in marks
        ):
            raise ValueError("Unknown original")
        # Stable on repeated marks. The same ranking is obtained by repeatedly
        # taking the most probable next position in the remaining multiset.
        return tuple(
            sorted(marks, key=lambda i: self.values[i - 1][1], reverse=not reverse)
        )

    def emit(self, table, reverse, multiset=None):
        if tuple(r.ink.digest for r in table.rows) != self.originals:
            raise ValueError("Attempted to use addresses from a different table")
        pending = list(self.order(reverse, multiset))
        marks = []
        while pending:
            glyph = table.rows[pending[0] - 1].ink
            # Remove the original addressed by the actual visible feedback.
            pending.remove(table.receive(glyph))
            marks.append(glyph)
        packet, feedback = table.transmit(marks)
        if feedback != self.order(reverse, multiset):
            raise ArithmeticError("Transmission changed a glyph")
        return packet, feedback


@torch.inference_mode()
def read(network, page, rectangles):
    if network.training:
        raise ValueError("Put the caption reader in evaluation mode")
    crops = labels(page, rectangles)
    x = (
        torch.from_numpy(crops[:, None]).to(
            next(network.parameters()).device, dtype=torch.float32
        )
        / 255
    )
    scores = network(x).tolist()
    originals = tuple(Glyph.from_image(page.crop(box)).digest for box in rectangles)
    return Sheet(
        tuple(hashlib.sha256(row).hexdigest() for row in crops),
        originals,
        tuple(map(tuple, scores)),
    )
