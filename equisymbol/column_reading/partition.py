"""Infer a reading path from empty space. Inputs need no language or page title.

Inspect a bounded number of horizontal bands. Inside each, a vertical split
is possible only through an unbroken corridor between ink on both sides.
Prefer persistent left margins over accidental word spaces. Coordinates always
refer to the original image, never to a scaled contact sheet.
"""

from dataclasses import dataclass
import math

import numpy as np
from PIL import Image, ImageOps


def bands(occupancy, gap=0):
    """All nonempty half-open intervals, joining internal gaps up to 'gap'."""
    indexes = np.flatnonzero(occupancy)
    if not len(indexes):
        return []
    edges = np.flatnonzero(np.diff(indexes) > 1 + gap)
    return [
        (int(indexes[i]), int(indexes[j]) + 1)
        for i, j in zip(
            np.r_[0, edges + 1], np.r_[edges, len(indexes) - 1], strict=True
        )
    ]


def contrast(image):
    # Dark or light type. Keep the scan exactly as received for recognition.
    grey = np.asarray(image.convert("L"))
    outer = np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])
    light = np.median(outer) > 127
    samples = grey if light else 255 - grey
    hist = np.bincount(samples.reshape(-1), minlength=256).astype(float)
    totals = hist.cumsum()
    ink = (hist * np.arange(256)).cumsum()
    numer = (ink * totals[-1] - totals * ink[-1]) ** 2
    den = totals * (totals[-1] - totals)
    cut = min(219, int((numer / np.maximum(1.0, den)).argmax()))
    return samples <= cut


def scale_of(mask):
    heights = []
    for strip in np.array_split(mask, 6, axis=1):
        heights.extend(j - i for i, j in bands(strip.any(axis=1), 1) if j - i >= 4)
    return max(4, int(np.median(heights))) if heights else 4


@dataclass(frozen=True)
class Region:
    box: tuple
    role: str


@dataclass(frozen=True)
class Plan:
    regions: tuple
    evidence: float
    corridor: tuple | None
    height: int

    def validate(self, width, height):
        total = 0
        done = []
        for r in self.regions:
            x, y, w, h = r.box
            if not (0 <= x < w <= width and 0 <= y < h <= height):
                raise ValueError("Empty or out-of-bounds panel")
            if any(
                max(x, a) < min(w, c) and max(y, b) < min(h, d) for a, b, c, d in done
            ):
                raise ValueError("Overlapping panels")
            total += (w - x) * (h - y)
            done.append(r.box)
        if total != width * height:
            raise ValueError("Incomplete page partition")
        return self

    def as_dict(self):
        return dict(
            regions=[dict(role=r.role, box=list(r.box)) for r in self.regions],
            evidence=self.evidence,
            corridor=self.corridor,
            height=self.height,
        )


def line_support(block, zoom):
    ys = bands(block.any(axis=1), max(1, zoom // 7))
    rows = []
    for i, j in ys:
        if j - i < max(3, zoom * 0.36):
            continue
        xs = np.flatnonzero(block[i:j].any(axis=0))
        if xs[-1] - xs[0] < zoom:
            continue
        rows.append((int(xs[0]), i, j))
    if len(rows) < 2:
        return None
    starts = np.array([q[0] for q in rows])
    baseline = np.percentile(starts, 20)
    repeats = int((np.abs(starts - baseline) <= zoom * 0.67).sum())
    if repeats < 2:
        return None
    return rows[0][1], rows[-1][2], len(rows), repeats, tuple(q[2] for q in rows)


def inspect(image):
    """Return an exact page partition, with one ordinary block by default."""
    width, height = image.size
    if (
        width * height > 16_000_000
        or min(width, height) < 2
        or max(width, height) > 16384
    ):
        raise ValueError("Use up to 16 megapixels")
    mask = contrast(image)
    zoom = scale_of(mask)
    one = Plan((Region((0, 0, width, height), "page"),), 0.0, None, zoom)
    if height < zoom * 3 or width < zoom * 7:
        return one
    blocks = bands(mask.any(axis=1), max(1, zoom // 8))
    cuts = [
        (a[1] + b[0]) // 2
        for a, b in zip(blocks, blocks[1:])
        if b[0] - a[1] >= max(3, zoom * 0.32)
    ]
    # At most four header and footer breaks, avoiding a quadratic search
    # through the scan lines of a long document.
    tops = [0] + [u for u in cuts if u <= height * 0.4][:4]
    bottoms = [height] + [u for u in reversed(cuts) if u >= height * 0.6][:4]
    whole = int(mask.sum())
    found = []
    for y in tops:
        for bottom in bottoms:
            if bottom - y < zoom * 3:
                continue
            body = mask[y:bottom]
            margin = body.sum(axis=0).cumsum()
            fraction = margin[-1] / max(1, whole)
            if fraction < 0.50:
                continue
            for i, j in bands(~body.any(axis=0)):
                gap = j - i
                if gap < max(5, zoom * 0.48) or i < width * 0.16 or j > width * 0.84:
                    continue
                mid = (i + j) // 2
                balance = min(margin[mid], margin[-1] - margin[mid]) / max(
                    margin[-1], 1
                )
                if balance < 0.09:
                    continue
                left = line_support(body[:, :mid], zoom)
                right = line_support(body[:, mid:], zoom)
                if left is None or right is None:
                    continue
                overlap = (min(left[1], right[1]) - max(left[0], right[0])) / zoom
                if overlap < 2.0:
                    continue
                persistence = min(left[3], right[3])
                size = min(left[2], right[2])
                ratio = gap / zoom
                # Aligned line endings are also consistent with repeated
                # wording. Require more than a word space in that case.
                aligned = left[2] == right[2] and all(
                    abs(a - b) <= zoom * 0.44
                    for a, b in zip(left[4], right[4], strict=True)
                )
                if (aligned and ratio < 1.40) or (ratio < 1 and persistence < 3):
                    continue
                mass = math.sqrt(balance * (1.0 - balance))
                strength = (
                    min(2.5, ratio) ** 0.30
                    * mass
                    * fraction**2
                    * math.log1p(size)
                    * math.sqrt(persistence)
                    * math.log1p(overlap)
                )
                found.append((float(strength), fraction, gap, -y, bottom, -mid, i, j))
    if not found:
        return one
    strength, _, _, ny, bottom, nmid, i, j = max(found)
    y, mid = -ny, -nmid
    regions = []
    if y:
        regions.append(Region((0, 0, width, y), "above"))
    regions.extend(
        [Region((0, y, mid, bottom), "left"), Region((mid, y, width, bottom), "right")]
    )
    if bottom < height:
        regions.append(Region((0, bottom, width, height), "below"))
    return Plan(tuple(regions), strength, (i, y, j, bottom), zoom).validate(
        width, height
    )


def camera_image(image):
    upright = ImageOps.exif_transpose(image).convert("RGBA")
    if upright.getextrema()[3][0] == 255:
        return upright
    white = Image.new("RGBA", upright.size, "white")
    white.alpha_composite(upright)
    return white
