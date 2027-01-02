"""Read the width of paper between two other predictions.

Inputs are a line image and a frozen camera's frame scores. All other steps
are independent of glyph labels, except for space, the CTC blank and Other.
"""

from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from equisymbol.letter_parts import camera as c, alphabet as a, eye

SPACE = a.IDS[" "]
LEVELS = (32, 80, 128, 192)
WIDTH = 10 + 4 * len(LEVELS)


def seen(logits):
    if (
        logits.ndim != 2
        or logits.shape[1] != a.COUNT
        or not torch.isfinite(logits).all()
    ):
        raise ArithmeticError("Invalid sequence scores")
    seq = eye.collapse(logits.argmax(-1).tolist())
    left = 0
    right = len(seq)
    while left < right and seq[left][0] == SPACE:
        left += 1
    while right > left and seq[right - 1][0] == SPACE:
        right -= 1
    if left == right:
        raise c.Unreadable("Empty line reading")
    return seq[left:right]


@dataclass(frozen=True)
class Site:
    left: int
    right: int
    start: int
    end: int
    permitted: bool
    peak: float
    present: bool


@dataclass(frozen=True)
class View:
    seq: list
    cuts: list
    positions: tuple
    sites: tuple
    features: np.ndarray

    def insert(self, active):
        """Reassign a contiguous white strip, keeping all nonspace marks."""
        flags = {}
        for yes, g in zip(active, self.sites, strict=True):
            if yes and g.permitted:
                flags[g.left] = (g.start, g.end)
        ids = []
        out = [0]
        for j, (k, _, _) in enumerate(self.seq):
            ids.append(k)
            if j in flags:
                start, end = flags[j]
                ids.append(SPACE)
                out.extend([start, end])
            else:
                out.append(self.cuts[j + 1])
        if (
            len(out) != len(ids) + 1
            or out[-1] != self.cuts[-1]
            or any(lft >= rgt for lft, rgt in zip(out, out[1:]))
        ):
            raise ValueError("Invalid resection of the original line")
        return ids, out


def best_gap(paths, mid, left, right):
    """Longest contiguous valley in one boundary's half-open ownership band."""
    if right <= left:
        return mid, mid
    start = max(0, int(np.searchsorted(paths[1], left, side="right")))
    end = int(np.searchsorted(paths[0], right))
    if start >= end:
        return mid, mid

    def pick(k):
        lo, hi = max(left, int(paths[0][k])), min(right, int(paths[1][k]))
        return (hi - lo, -abs((lo + hi) - 2 * mid), -lo, lo, hi)

    v = max(map(pick, range(start, end)))
    return v[-2:]


def analyze(body, width, logits):
    seq = seen(logits)
    cuts = c.partition(body, width, seq)
    where = tuple(k for k, (label, _, _) in enumerate(seq) if label != SPACE)
    if len(where) == 1:
        return View(seq, cuts, where, (), np.empty((0, WIDTH), np.float32))
    odds = (logits[:, SPACE] - logits[:, 0]).float().cpu().numpy()
    peak = body.max(axis=0)
    h, w = body.shape
    light = [np.asarray(c.runs(peak < t), np.int32).reshape(-1, 2).T for t in LEVELS]
    sites = []
    values = []
    gaps = []
    for i, j in zip(where, where[1:]):
        _, a0, a1 = seq[i]
        _, b0, b1 = seq[j]
        b = cuts[i + 1]
        left = (cuts[i] + b + 1) // 2
        right = (cuts[j] + cuts[j + 1]) // 2
        # Adjacent edges have disjoint ownership bands, including odd-sized
        # letter crops. Leave each original crop at least its central pixel.
        left = max(left, (cuts[i] + cuts[i + 1]) // 2 + 1)
        right = min(right, (cuts[j] + cuts[j + 1]) // 2)
        choices = [best_gap(z, b, left, right) for z in light]
        x, y = choices[0]
        present = j != i + 1
        eligible = not present and y > x and max(seq[i][0], seq[j][0]) < a.OTHER
        side = (y - x) // 3
        between = odds[a1:b0]
        p = max(-40.0, float(np.max(between, initial=-40.0)))
        sites.append(Site(i, j, x + side, y - side, eligible, p, present))
        d = 2 * (b0 + b1 - a0 - a1) * w / width
        gap = [r - lft for lft, r in choices]
        gaps.append(gap)
        values.append(
            [
                p,
                max(-40.0, float(np.mean(between))) if between.size else -40.0,
                b0 - a1,
                d / h,
                (b - cuts[i]) / h,
                (cuts[j + 1] - cuts[j]) / h,
                (x + y - 2 * b) / (2 * h),
                1 / h,
                float(peak[b]) / 255,
                max(0.0, d - gap[0]) / h,
            ]
        )
    gaps = np.array(gaps, dtype=float)
    q25, q50, q90 = np.percentile(gaps, [25, 50, 90], axis=0)
    # The scale terms let a short group of dots differ from a long line.
    features = np.column_stack(
        [
            np.array(values),
            gaps / h,
            (gaps - q50) / h,
            (gaps + 0.5) / (q90 + 0.5),
            (gaps - q25) / (1 + q90 - q25),
        ]
    )
    if features.shape != (len(sites), WIDTH) or not np.isfinite(features).all():
        raise ArithmeticError("Invalid boundary score inputs")
    return View(seq, cuts, where, tuple(sites), features.astype(np.float32))


class Spaces(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("unit", torch.ones(WIDTH))
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, values):
        return self.net(((values - self.center) / self.unit).clamp(-8, 8)).squeeze(-1)


@dataclass(frozen=True)
class Rules:
    model: Spaces
    cutoff: float
    threshold: float

    @torch.inference_mode()
    def separate(self, view, name):
        if name == "parts":
            return [v[0] for v in view.seq], view.cuts
        if name == "peak":
            need = [s.peak >= self.cutoff for s in view.sites]
        elif name == "gaps":
            vals = self.model(torch.from_numpy(view.features)).tolist()
            if not all(map(math.isfinite, vals)):
                raise ValueError("Invalid word spacing projection")
            need = [v >= self.threshold for v in vals]
        else:
            raise ValueError("Select the original, peak or spatial rule")
        return view.insert(need)
