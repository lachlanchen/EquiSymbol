"""Localized vertical print as original, individually addressable pictures.

The proposal network sees only the photographed page. Learned readout is a
separate projection. No transcript or glyph ID is needed by the image layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load

from .stream_single_ctc import winner
from .stream_letterpress import STEP, CellVotes, deink, votes
from .stream_capture import Capture
from .stream_folio import Folio, Glyph, size_ok
from .glyph_orientation import Orientation


@dataclass(frozen=True)
class Policy:
    scale: int = 1024
    floor: float = 0.6
    views: tuple = (24, 28)
    expand: float = 1.0
    omit: float = 0.0
    support: int = 8
    density: float = 0.58

    def __post_init__(self):
        if (
            not 256 <= self.scale <= 2048
            or not 0.0 <= self.floor <= 1.0
            or not 0.55 <= self.expand <= 1.5
            or not 0 <= self.omit <= 1
            or self.support < 2
            or not 0 < self.density <= 1
            or not 1 <= len(self.views) <= 5
            or any(not isinstance(s, int) or abs(s) < 15 or abs(s) > 32 for s in self.views)
        ):
            raise ValueError("Invalid print policy")


@dataclass(frozen=True, slots=True)
class Box:
    rect: tuple[int, int, int, int]
    column: int
    confidence: float


def consolidate(xywhp):
    """Merge local centre votes first. Size-relative voting protects small print."""
    if xywhp.ndim != 2 or xywhp.shape[1] != 5:
        raise ValueError("Require centre votes")
    if not len(xywhp):
        return xywhp
    # Bounded spatial hashing. Most lattice points pool to the same cell.
    bins = {}
    groups = []
    step = 32
    for j in np.argsort(-xywhp[:, 4], kind="stable"):
        x, y, w, h, p = xywhp[j]
        i, k = int(x // step), int(y // step)
        closest = 0.46**2
        target = None
        for a in range(i - 1, i + 2):
            for b in range(k - 1, k + 2):
                for idx in bins.get((a, b), ()):
                    xx, yy, ww, hh, _, _ = groups[idx]
                    dist = ((x - xx) / (0.5 * (w + ww))) ** 2 + ((y - yy) / (0.5 * (h + hh))) ** 2
                    if dist < closest:
                        target, closest = idx, dist
        if target is None:
            bins.setdefault((i, k), []).append(len(groups))
            groups.append([x, y, w, h, p, p * p])
        else:
            xx, yy, ww, hh, peak, m = groups[target]
            s = p * p / (m + p * p)
            groups[target] = [
                xx + s * (x - xx),
                yy + s * (y - yy),
                ww + s * (w - ww),
                hh + s * (h - hh),
                peak,
                m + p * p,
            ]
    row = np.array(groups)
    # The target bowl has integral pi*(1-exp(-20*0.32**2))/20.
    # Use a soft penalty for small islands of centre votes.
    x, y, w, h, peak, sq = row.T
    score = peak * np.minimum(1, sq * STEP**2 / (w * h * 0.093)) ** 0.33
    return np.column_stack((x, y, w, h, score))


def slope(boxes):
    """Median same-column offset over nearby rows, ignoring page margins."""
    x, y, w, h, _ = boxes.T
    if len(boxes) < 5:
        return 0.0
    idx = np.argsort(y)
    yy = y[idx]
    fits = []
    for a, j in enumerate(idx):
        b = yy.searchsorted(y[j] + h[j] * 0.67)
        e = yy.searchsorted(y[j] + h[j] * 2.6)
        if e <= b:
            continue
        tail = idx[b:e]
        tail = tail[np.abs(x[tail] - x[j]) < w[j] * 0.36]
        if tail.size:
            i = tail[-1]
            fits.append((x[i] - x[j]) / (y[i] - y[j]))
    return float(np.clip(np.median(fits), -0.06, 0.06)) if fits else 0.0


def order(boxes):
    """Right to left columns. Robust against split columns and small skew."""
    if len(boxes) > 4096:
        raise ValueError("Too many regions for one page")
    if not len(boxes):
        return []
    x, y, w, h, p = boxes.T
    # Facing pages may have different slopes at their outer edges.
    u = x.copy()
    mid = (np.max(x) + np.min(x)) * 0.5
    for side in (x < mid, x >= mid):
        u[side] -= slope(boxes[side]) * (y[side] - y.mean())
    groups = []
    for j in np.argsort(-p, kind="stable"):
        closest = 0.41
        found = None
        for i, (xx, ww, _, _) in enumerate(groups):
            err = abs(u[j] - xx) / (0.5 * (ww + w[j]))
            if err < closest:
                closest, found = err, i
        if found is None:
            groups.append([u[j], w[j], p[j], [int(j)]])
        else:
            xx, ww, m, a = groups[found]
            s = p[j] / (m + p[j])
            a.append(int(j))
            groups[found] = [xx + s * (u[j] - xx), ww + s * (w[j] - ww), m + p[j], a]
    return [sorted(a, key=lambda j: y[j]) for _, _, _, a in sorted(groups, key=lambda v: -v[0])]


def positions(groups, wh, policy):
    keep = groups[groups[:, 4] >= policy.floor].copy()
    if not len(keep) or len(keep) > 4096:
        return []
    width, height = wh
    table = order(keep)
    # A word or a horizontal title should not be reinterpreted as a book.
    substantial = sum(len(g) for g in table if len(g) >= 4)
    if substantial < max(policy.support, policy.density * len(keep)):
        return []
    result = []
    for i, g in enumerate(table):
        for j in g:
            x, y, w, h, p = keep[j]
            dx, dy = 0.5 * w * policy.expand, 0.5 * h * policy.expand
            box = (
                max(0, round(x - dx)),
                max(0, round(y - dy)),
                min(width, round(x + dx)),
                min(height, round(y + dy)),
            )
            if box[2] > box[0] + 1 and box[3] > box[1] + 1:
                result.append(Box(box, i, float(p)))
    return result


def crops(ink, boxes, sizes):
    """Square normalized and edge-trimmed views. Never change source pixels."""
    batch = np.zeros((len(boxes), len(sizes), 1, 32, 40), dtype=np.float32)
    for j, b in enumerate(boxes):
        left, t, r, d = b.rect
        src = ink[t:d, left:r]
        for k, size in enumerate(sizes):
            patch = src
            if size < 0:
                # Suppress thin ruling before estimating the local ink extent.
                mask = src > 0.28
                xs = np.flatnonzero(mask.mean(0) > 0.04)
                ys = np.flatnonzero(mask.mean(1) > 0.04)
                if len(xs) and len(ys):
                    patch = src[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
                size = -size
            h, w = patch.shape
            rate = size / max(h, w)
            m, n = max(1, round(h * rate)), max(1, round(w * rate))
            top, left = (32 - m) // 2, (40 - n) // 2
            small = cv2.resize(
                patch, (n, m), interpolation=cv2.INTER_AREA if rate < 1 else cv2.INTER_LINEAR
            )
            batch[j, k, 0, top : top + m, left : left + n] = small
    return batch


@torch.inference_mode()
def read_boxes(line, ink, boxes, views, *, dense=False):
    if not boxes:
        return
    for j in range(0, len(boxes), 96):
        batch = crops(ink, boxes[j : j + 96], views)
        batch = (
            torch.from_numpy(batch)
            .flatten(0, 1)
            .to(line.weight.device, memory_format=torch.channels_last)
        )
        feat = line.optical_features(batch)
        choices = winner(feat, line.weight, views=len(views), all_groups=dense)
        yield from zip(
            choices.indices.tolist(),
            choices.probability.tolist(),
            choices.opened.tolist(),
            choices.runner_up.tolist(),
            strict=True,
        )


class Columns:
    """A network inside the existing capture layer. None means defer to the camera."""

    def __init__(self, reader, net, policy):
        self.reader = reader
        self.net = net.eval().to(memory_format=torch.channels_last)
        self.policy = policy

    @classmethod
    def load(cls, reader, file, expected, policy):
        data = Path(file).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("Unknown cell detector")
        net = CellVotes()
        net.load_state_dict(load(data), strict=True)
        return cls(reader, net, policy)

    @torch.inference_mode()
    def propose(self, image, scale=None):
        if not size_ok(*image.size) or min(image.size) < 32:
            return np.empty((0, 5))
        scale = scale or self.policy.scale
        rate = min(2.5, scale / max(image.size))
        w, h = (max(1, round(n * rate)) for n in image.size)
        a = deink(image.resize((w, h), resample=2))
        ink = np.pad(a, ((0, -h % STEP), (0, -w % STEP)))
        out = self.net(torch.from_numpy(ink)[None, None]).numpy()[0]
        table = consolidate(votes(out))
        table[:, :4] *= np.array([image.width / w, image.height / h] * 2)
        return table

    def capture(self, image, boxes, decoded, *, threshold=None):
        if not boxes:
            return None
        if threshold is None:
            threshold = self.policy.omit
        cells = []
        for b, (idx, mass, *_) in zip(boxes, decoded, strict=True):
            guess = self.reader.alphabet[idx] if mass >= threshold else None
            cells.append(
                Glyph.from_image(
                    image.crop(b.rect),
                    box=b.rect,
                    line=b.column,
                    suggested=guess,
                    confidence=min(1.0, mass),
                    method="letterpress",
                )
            )
        folio = Folio(tuple(cells))
        view = self.reader.emit(
            folio.project(suggestions=True), source="image", orientation=Orientation(0, True)
        )
        return Capture(view, folio, "columns", image, image)

    def __call__(self, image):
        marks = positions(self.propose(image), image.size, self.policy)
        if not marks:
            return None
        decoded = read_boxes(self.reader.line, deink(image), marks, self.policy.views)
        return self.capture(image, marks, decoded)
