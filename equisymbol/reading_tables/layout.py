"""Infer grid cuts from print alone, before reading words or seeing a question."""

from dataclasses import dataclass
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Grid:
    x: tuple[int, ...]
    y: tuple[int, ...]
    column_hint: str
    row_hint: str

    def __post_init__(self):
        for edges in (self.x, self.y):
            if not 2 <= len(edges) <= 65 or any(
                b - a < 5 for a, b in zip(edges, edges[1:])
            ):
                raise ValueError("Grid edges too close or too many")
        if (
            not 2 <= len(self.x) - 1 <= 16
            or (len(self.x) - 1) * (len(self.y) - 1) > 180
        ):
            raise ValueError("Use a smaller table with at least two columns")

    def boxes(self):
        for r, (top, bot) in enumerate(zip(self.y, self.y[1:])):
            for j, (left, right) in enumerate(zip(self.x, self.x[1:])):
                yield r, j, (left, top, right, bot)


def runs(mask, gap=0):
    (v,) = np.nonzero(mask)
    if v.size:
        points = np.flatnonzero(np.diff(v) > 1 + gap)
        for a, b in zip(np.r_[0, points + 1], np.r_[points, len(v) - 1], strict=True):
            yield int(v[a]), int(v[b] + 1)


def seams(gray, axis):
    """Prefer a long straight rule or change of background over a whitespace valley."""
    changes = np.abs(np.diff(gray, axis=axis)) >= 14
    frac = changes.mean(axis=1 - axis)
    length = gray.shape[axis]
    margin = max(8, min(18, length // 45))
    return tuple(
        (a + b + 1) // 2
        for a, b in runs(frac >= 0.51, 4)
        if a >= margin and b + margin < length
    )


def unmixed(picture, trim=0):
    """A temporary contrast plane. The return stream always samples the input instead."""
    rgb = np.asarray(picture.convert("RGB"))
    height, width = rgb.shape[:2]
    if min(height, width) < 3:
        raise ValueError("Empty cell")
    border = min((min(width, height) - 3) // 2, trim)
    region = rgb[border : height - border, border : width - border]
    # The modal paper colour and a robust contrast stretch work on shaded rows
    # and on reversed headings. A line of colourful controls can be isolated
    # from black text, while a uniformly coloured text line is retained.
    gray = np.asarray(Image.fromarray(region).convert("L"))
    paper = int(np.argmax(np.bincount(gray.reshape(-1), minlength=256)))
    base = (
        np.median(region[gray == paper][::4], axis=0)
        if gray.size < 2000000
        else np.array([paper] * 3)
    )
    diff = np.abs(gray.astype(np.int16) - paper)
    usable = diff > 28
    ignored = []
    if usable.any() and region.size < 6000000:
        ink = region[usable].astype(np.int16)
        colour = np.ptp(ink, axis=1)
        neutral = colour < max(34, int(np.ptp(base)) + 10)
        flagged = np.zeros(gray.shape, bool)
        flagged[usable] = neutral
        ordinary = flagged.sum()
        if ordinary >= 50 and 2 * ordinary > len(ink):
            for a, b in runs(usable.any(axis=1), 2):
                if (
                    flagged[a:b].sum() * 5 < usable[a:b].sum()
                    and usable[a:b].sum() > 20
                ):
                    active = np.flatnonzero(usable[a:b].any(axis=0))
                    ignored.append(
                        [
                            int(active[0]) + border,
                            a + border,
                            int(active[-1]) + border + 1,
                            b + border,
                        ]
                    )
                    diff[a:b] = 0
    ceiling = int(diff.max())
    plane = np.full((height, width), 255, np.uint8)
    if ceiling >= 28:
        plane[border : height - border, border : width - border] = 255 - np.minimum(
            255, (diff.astype(np.int32) * 255 + ceiling // 2) // ceiling
        ).astype(np.uint8)
    return Image.fromarray(plane), ignored


def unruled(gray):
    # Locate repeated parallel text runs. A continuation normally populates
    # only a subset of the columns, with less leading than a fresh row.
    m = int(np.argmax(np.bincount(gray.ravel(), minlength=256)))
    mask = np.abs(gray - m) >= 48
    lines = [(a, b) for a, b in runs(mask.any(axis=1), 2) if b - a >= 4]
    if len(lines) < 2:
        raise ValueError("Use at least two visible rows")
    size = max(7, float(np.median([b - a for a, b in lines])))
    return lines, mask, size


def gutters(mask, lines, size):
    length = mask.shape[1]
    gaps = []
    for a, b in runs(~mask.any(axis=0)):
        if not a or b == length or b - a < size * 0.6:
            continue
        # A repeated left edge is stronger evidence than coincident word breaks.
        count = 0
        for start, stop in lines:
            ink = mask[start:stop].any(axis=0)
            if ink[:a].any() and ink[b : b + int(size * 0.5)].any():
                count += 1
        if count >= 2 and (b - a >= size * 0.87 or count >= 0.6 * len(lines)):
            gaps.append((a + b) // 2)
    if not gaps:
        raise ValueError(
            "No stable column gutter. Include the borders or paste tab-separated text"
        )
    return tuple(gaps)


def breaks(mask, lines, edges, size):
    occ = []
    for a, b in lines:
        present = tuple(
            i for i, (x, y) in enumerate(zip(edges, edges[1:])) if mask[a:b, x:y].any()
        )
        occ.append(present)
    for i in range(1, len(lines)):
        gap = lines[i][0] - lines[i - 1][1]
        same = len(occ[i]) >= 2 and len(occ[i]) >= 0.67 * (len(edges) - 1)
        if (
            same
            or gap > size * 0.66
            or (0 in occ[i] and 0 not in occ[i - 1] and len(occ[i]) > 1)
        ):
            yield (lines[i][0] + lines[i - 1][1]) // 2


def find(picture):
    if min(picture.size) < 14 or picture.width * picture.height > 16000000:
        raise ValueError("Use a table crop up to 16 megapixels")
    gray = np.asarray(picture.convert("L"), dtype=np.int16)
    cols = seams(gray, 1)
    rows = seams(gray, 0)
    a, b = "seams", "seams"
    if not cols or not rows:
        lines, mask, size = unruled(gray)
        if not cols:
            cols = gutters(mask, lines, size)
            a = "gutters"
        if not rows:
            rows = tuple(breaks(mask, lines, (0, *cols, picture.width), size))
            b = "leading"
    return Grid((0, *cols, picture.width), (0, *rows, picture.height), a, b)
