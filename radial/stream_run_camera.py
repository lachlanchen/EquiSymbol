"""A selective visual layer for one run of unfamiliar drawings.

The same network sees both axes. Its output is an ordered partition, never a
name. All decisions refer to preview pixels. Every delivered rectangle is a
slice of the original oriented image, including alpha and invisible colour.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from safetensors.torch import load_file

from .glyph_input import GlyphInput
from .stream_folio import Folio, Glyph, size_ok
from .stream_ink_crossings import Capture, decide
from .stream_one_sign import original

H, W = 48, 192
S = W // 4
LIMIT = 8
ORDER = LIMIT - 1
PRIOR = 0.8
WEIGHT = Path("models/glyph-stream/reading/scalar/runs.safetensors")


def preview(g):
    """Grayscale to two fixed-size views. Flatten alpha before calling."""
    if not isinstance(g, np.ndarray) or g.ndim != 2 or g.dtype != np.uint8 or min(g.shape) < 1:
        raise ValueError("Require a nonempty grayscale plane")
    h, w = g.shape
    ink = 255 - g
    # Area interpolation preserves narrow lines and their evidence of contact.
    u = cv2.resize(ink, (W, H), interpolation=cv2.INTER_AREA)
    v = cv2.resize(ink, (H, W), interpolation=cv2.INTER_AREA)
    return np.stack((u, v.T)), np.float32(np.clip(np.log(w / h), -4, 4))


def plane(im):
    if im.mode != "RGBA":
        raise ValueError("Use the oriented original pixels")
    g = Image.new("L", im.size, 255)
    g.paste(im.convert("L"), mask=im.getchannel("A"))
    return np.asarray(g)


def natural(i):
    return isinstance(i, int) and not isinstance(i, bool)


def label(n, vertical):
    if not natural(n) or not 2 <= n <= LIMIT or not isinstance(vertical, bool):
        raise ValueError("Require two through eight marks and an axis")
    return n - 1 + ORDER * int(vertical)


def decode(i):
    if not natural(i) or not 1 <= i <= 2 * ORDER:
        raise ValueError("No strip at this class")
    return (i - 1) % ORDER + 2, i > ORDER


def block(cin, cout, step=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, step, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU())


class Runs(nn.Module):
    """Categorical axis/count with a shared refuse logit and seven ordered seam maps."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            block(1, 16, 2),
            block(16, 24, 2),
            block(24, 32, (2, 1)),
            block(32, 48, (2, 1)),
            block(48, 64, (3, 1)),
        )
        self.local = nn.Sequential(
            nn.Conv1d(64, 64, 5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Conv1d(64, ORDER, 1),
        )
        self.global_features = nn.Sequential(nn.AvgPool1d(4, 4), nn.Flatten())
        self.context = nn.Sequential(nn.Linear(64 * (S // 4) + 1, 144), nn.LayerNorm(144), nn.SiLU())
        self.score = nn.Linear(144, ORDER)
        self.seams = nn.Linear(144, ORDER * S)

    def forward(self, images, aspect):
        if (
            images.ndim != 4
            or tuple(images.shape[1:]) != (2, H, W)
            or aspect.shape != (len(images),)
            or images.dtype != torch.uint8
        ):
            raise ValueError("Supply a pair of previews and one log aspect per image")
        n = len(images)
        x = images.reshape(-1, 1, H, W).float() * (1 / 255.0)
        ratios = torch.stack((aspect, -aspect), 1).reshape(-1, 1)
        h = self.features(x).squeeze(2)
        p = self.global_features(h)
        c = self.context(torch.cat((p, ratios.to(p)), 1))
        logits = self.score(c).reshape(n, 2 * ORDER).float()
        grid = self.seams(c).reshape(-1, ORDER, S).float() + self.local(h).float()
        return torch.cat((logits.new_zeros((n, 1)), logits), 1), grid.reshape(n, 2, ORDER, S)

    @staticmethod
    def positions(grid, classes):
        """Ordinal seam scores include a weak equal-spacing prior at the chosen count."""
        if grid.ndim != 4 or tuple(grid.shape[1:]) != (2, ORDER, S) or classes.shape != (len(grid),):
            raise ValueError("Require one count and pair of seam maps per image")
        k = (classes - 1).clamp_min(0)
        g = grid[torch.arange(len(k), device=k.device), k // ORDER]
        n = (k % ORDER + 2).float()[:, None, None]
        t = (torch.arange(S, device=k.device) + 0.5) / S
        j = torch.arange(1, LIMIT, device=k.device)[:, None]
        return g - 0.5 * ((t * n - j) / 0.68).square()


def rank_cutoff(negatives):
    a = np.asarray(negatives, np.float64)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Use a nonempty vector of negative-case probabilities")
    return max(PRIOR, float(np.sort(a)[-1 - len(a) // 1000]))


def ordered(scores, margin):
    """Maximize the sum for strictly increasing cuts in O(number of seams × width).

    Column k scores a cut at k+1, between columns k and k+1 of the original.
    Prefix maxima retain the earliest predecessor in a tie.
    """
    if (
        not isinstance(scores, np.ndarray)
        or scores.ndim != 2
        or not np.isfinite(scores).all()
        or scores.dtype.kind != "f"
        or not natural(margin)
        or margin < 1
    ):
        raise ValueError("Require real finite boundary scores and a positive gap")
    k, w = scores.shape
    if not 1 <= k < LIMIT or (k + 1) * margin > w + 1:
        raise ValueError("The image cannot contain this many intervals")
    ids = np.arange(w)
    state = np.full(w, -np.inf)
    state[margin - 1 :] = scores[0, margin - 1 :]
    steps = []
    for j in range(1, k):
        peak = np.maximum.accumulate(state)
        first = np.maximum.accumulate(np.where(state > np.r_[-np.inf, peak[:-1]], ids, 0))
        active = ids >= margin
        prev = np.maximum(0, ids - margin)
        state = np.where(active, peak[prev] + scores[j], -np.inf)
        steps.append(first[prev])
    u = int(np.argmax(state[: w + 1 - margin]))
    result = [u + 1]
    for step in reversed(steps):
        u = int(step[u])
        result.append(u + 1)
    return tuple(reversed(result))


def boundaries(gray, vertical, grid):
    """Refine decisions at native resolution with a cost for cutting through strokes."""
    g = np.ascontiguousarray(gray.T if vertical else gray)
    h, w = g.shape
    k = len(grid)
    if not 0 < k < LIMIT or grid.shape != (k, S) or w < k + 1:
        raise ValueError("Incompatible image and number of seams")
    _, mask = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if int(mask.sum()) > mask.size // 2:
        mask = 1 - mask
    bridge = (mask[:, 1:] & mask[:, :-1]).sum(0, dtype=np.int64) / h
    attention = mask.sum(0, dtype=np.int64) / h
    penalty = 4.0 * np.sqrt(bridge) + 0.9 * (attention[1:] + attention[:-1])
    centers = (np.arange(S) + 0.5) * w / S
    edges = np.arange(1, w)
    location = np.stack([np.interp(edges, centers, r) for r in grid])
    return ordered(location - penalty[None, :], max(1, w // (4 * (k + 1))))


def rectangles(size, vertical, cuts):
    w, h = size
    end = h if vertical else w
    points = (0, *cuts, end)
    if not 1 <= len(cuts) < LIMIT or any(not natural(j) or j <= i for i, j in zip(points, points[1:])):
        raise ValueError("Cuts must be strictly inside and ordered")
    return tuple((0, a, w, b) if vertical else (a, 0, b, h) for a, b in zip(points, points[1:]))


def join(folio, vertical):
    """Concatenate a run of adjacent original planes without consulting a spelling."""
    if not isinstance(vertical, bool) or not 2 <= len(folio) <= LIMIT:
        raise ValueError("Expected one extracted line and its orientation")
    a = [g.height if vertical else g.width for g in folio.cells]
    b = [g.width if vertical else g.height for g in folio.cells]
    size = (b[0], sum(a)) if vertical else (sum(a), b[0])
    if min(b) != max(b) or not size_ok(*size):
        raise ValueError("No rectangular reconstruction")
    result = Image.new("RGBA", size)
    for r, g in zip(
        rectangles(size, vertical, tuple(map(int, np.cumsum(a)[:-1]))), folio.cells, strict=True
    ):
        result.paste(Image.frombytes("RGBA", (g.width, g.height), g.rgba), r)
    return result


@dataclass(frozen=True)
class Plan:
    axis: int
    count: int
    confidence: float
    cuts: tuple[int, ...]

    def boxes(self, size):
        if self.axis not in (0, 1) or self.count != len(self.cuts) + 1:
            raise ValueError("No accepted run")
        return rectangles(size, self.axis == 1, self.cuts)


@dataclass(frozen=True)
class Reader:
    network: Runs
    threshold: float
    digest: str

    @classmethod
    def open(cls, path, digest, cut, device="cpu"):
        if sha256(Path(path).read_bytes()).hexdigest() != digest or not PRIOR <= cut <= 1:
            raise ValueError("Unverified run model")
        net = Runs()
        net.load_state_dict(load_file(str(path)), strict=True)
        return cls(net.requires_grad_(False).to(device).eval(), cut, digest)

    @torch.inference_mode()
    def plan(self, im):
        if not size_ok(*im.size) or min(im.size) < 8:
            return Plan(-1, 0, 0.0, ())
        g = plane(im)
        if g.min() == g.max():
            return Plan(-1, 0, 0.0, ())
        img, log_ratio = preview(g)
        dev = next(self.network.parameters()).device
        logits, grid = self.network(
            torch.from_numpy(img).unsqueeze(0).to(dev), torch.tensor([log_ratio], device=dev)
        )
        p = logits.softmax(1)
        prob, idx = p[:, 1:].max(1)
        conf = float(prob[0])
        if not 0 <= conf <= 1:
            raise ArithmeticError("Nonfinite run confidence")
        if conf <= self.threshold:
            return Plan(-1, 0, conf, ())
        n, v = decode(int(idx[0]) + 1)
        if im.size[int(v)] < n:
            return Plan(-1, 0, conf, ())
        scores = self.network.positions(grid, idx + 1)[0, : n - 1].cpu().numpy()
        return Plan(int(v), n, conf, boundaries(g, v, scores))


class RunInput(Capture):
    """Compose the whole-sign route, a run layer and the original line reader."""

    def __init__(self, existing: Capture, reader: Reader):
        super().__init__(
            existing.sensor, existing.limit, release=existing.release, device=existing.device
        )
        self.reader = reader

    def part(self, value):
        if not isinstance(value, bytes):
            return super().part(value)
        im = original(value)
        choice = decide(self.sensor, self.limit, im)
        if choice.kept:
            plan = None
            boxes = ((0, 0, *im.size),)
            output = Folio((Glyph.from_image(im),))
            how = "whole"
        else:
            plan = self.reader.plan(im)
            if plan.count == 0:
                output, record = GlyphInput.part(self, value)
                how = None
            else:
                boxes = plan.boxes(im.size)
                output = Folio(tuple(Glyph.from_image(im.crop(box)) for box in boxes))
                how = "run"
        if how is not None:
            record = dict(
                kind="image",
                mode=how,
                source=sha256(value).hexdigest(),
                size=im.size,
                turns=0,
                skew=0.0,
                boxes=boxes,
                origins=tuple(range(len(boxes))),
            )
        return output, dict(
            **record,
            whole_probability=choice.score,
            whole_threshold=self.sensor.threshold,
            whole_model=self.sensor.weight_sha,
            whole_crossings=choice.crossings,
            whole_limit=self.limit,
            whole_veto=choice.proposed and not choice.kept,
            run_probability=plan.confidence if plan else None,
            run_threshold=self.reader.threshold,
            run_model=self.reader.digest,
            run_axis=plan.axis if plan else None,
        )
