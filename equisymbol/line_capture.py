"""A line recognizer with two synchronized outputs, proposed glyphs and source windows.

The visual alphabet is derived from the trained type case. Only a coordinate in
that alphabet is interpreted. An out-of-alphabet emission keeps the source crop.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np

from radial.stream_folio import Folio, Glyph
from . import line_alphabet as a, page_paragraphs as geometry, article

MAX_ROWS = 32768
LIMIT = 4096


@lru_cache(maxsize=1)
def symbols():
    # At the paper boundary index 0 means a space, -1 means the original crop.
    by_key = sorted(a.glyphs(), key=lambda r: r[1] != " ")
    lookup = {char: i for i, (_, char, _) in enumerate(by_key)}
    table = (-2,) + tuple(lookup[c] for _, c, _ in a.glyphs()) + (-1,)
    return tuple(x[2] for x in by_key), table, tuple(x[1] for x in by_key)


def intervals(image):
    mask = geometry._paper(image)
    return [tuple(map(int, r)) for r in geometry._rows(mask)]


def diagnostic(address, rows, i):
    """The prespecified character check uses no predicted characters."""
    x, y, r, b = rows[i]
    h = b - y
    return (
        address.column in (1, 2)
        and 10 <= h <= 40
        and r - x >= 12 * h
        and (not i or rows[i - 1][3] < y)
        and (i + 1 == len(rows) or rows[i + 1][1] > b)
    )


def prepare(image):
    gray = np.asarray(image.convert("L"))
    negative = np.count_nonzero(gray < 128) * 2 > gray.size
    return gray if negative else 255 - gray


def align(codes, rect, width, ink):
    """Greedy CTC with contiguous source support. Each cut is a positive half-open box."""
    if not 0 < width <= a.BOUND - 2 * a.MARGIN:
        raise ValueError("Invalid line width")
    left, y, right, b = rect
    cols = right - left
    if cols < 1 or b <= y:
        raise ValueError("Invalid line box")
    table = symbols()[1]
    v = np.asarray(codes)
    if v.ndim != 1 or v.size == 0 or v.min() < 0 or v.max() >= len(table):
        raise ValueError("Invalid frame path")
    heads = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    ends = np.r_[heads[1:], len(v)]
    use = v[heads] != 0
    heads, ends = heads[use], ends[use]
    n = len(heads)
    if n == 0:
        return []
    if n > cols:
        raise ValueError("More proposals than observed columns")
    # Two stride-2 convolutions. Frame j samples the neighborhood of pixel 4*j.
    centers = ((heads + ends - 1) * (a.STRIDE / 2) + 0.5 - a.MARGIN) * cols / width
    split = np.rint((centers[:-1] + centers[1:]) * 0.5).astype(int)
    # Choose a low-ink seam near each proposed boundary without crossing another boundary.
    half = min(5, int((b - y) * 0.14))
    if n > 1 and half:
        density = ink[y:b, left:right].astype(np.float32).mean(axis=0)
        shift = np.arange(-half, half + 1)
        proposals = np.clip(split[:, None] + shift, 1, cols - 1)
        cost = 0.5 * (density[proposals - 1] + density[proposals]) + np.abs(shift) * 5
        split = proposals[np.arange(n - 1), np.argmin(cost, axis=1)]
    gaps = np.maximum.accumulate(np.clip(split - np.arange(1, n), 0, cols - n))
    cuts = [left, *map(int, left + np.arange(1, n) + gaps), right]
    return [
        (x, y, r, b, table[int(v[i])], 0)
        for x, r, i in zip(cuts[:-1], cuts[1:], heads, strict=True)
    ]


def spacer(ink, prev, following):
    # The line separator is explicit provenance. It is never an inferred source letter.
    x, y = following[:2]
    a0, b0 = min(prev[3], y), max(prev[3], y)
    window = ink[a0:b0]
    if window.size:
        z, j = map(int, np.unravel_index(window.argmin(), window.shape))
        y = a0 + z
        x = j
    else:
        x = max(0, x - 1)
    return (x, y, x + 1, y + 1, 0, 1)


def to_reading(image, cuts):
    register = symbols()[0]
    if not 1 <= len(cuts) <= LIMIT:
        raise ValueError("Use a readable block up to 4,096 glyphs")
    cells = tuple(
        register[k] if k >= 0 else Glyph.from_image(image.crop((x, y, r, b)))
        for x, y, r, b, k, _ in cuts
    )
    return article.Reading(Folio(cells), image, np.asarray(cuts, dtype="<i4"))


def merge(image, ink, lines):
    chars = symbols()[2]
    out = []
    for row in lines:
        if not row:
            continue
        if out:
            before = out[-1][4]
            next_code = row[0][4]
            if (
                len(out) > 1
                and before >= 0
                and chars[before] == "-"
                and out[-2][4] >= 0
                and chars[out[-2][4]].isalpha()
                and next_code >= 0
                and chars[next_code].islower()
            ):
                out.pop()
            elif before != 0 and next_code != 0:
                out.append(spacer(ink, out[-1], row[0]))
        out.extend(row)
        if len(out) > LIMIT + 1:
            raise ValueError("This block is too long")
    return to_reading(image, out)


@dataclass(frozen=True, slots=True)
class Block:
    reading: article.Reading | None
    reason: str | None
    lines: tuple


class Camera:
    def __init__(self, network, device, release):
        self.network, self.device, self.release = network, device, release

    @classmethod
    def load(cls, path, sha, device="cpu"):
        import torch
        from safetensors.torch import load
        from .line_encoder import Eye

        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != sha:
            raise ValueError("Unverified line weights")
        net = Eye()
        net.load_state_dict(load(raw), strict=True)
        net = (
            net.requires_grad_(False)
            .eval()
            .to(device=device, memory_format=torch.channels_last)
        )
        return cls(net, str(device), sha)

    def _paths(self, items):
        import torch

        buckets = defaultdict(list)
        for i, (plane, _) in enumerate(items):
            capacity = max(a.WIDTH, ((plane.shape[1] + 255) // 256) * 256)
            buckets[capacity].append((i, plane))
        labels = [None] * len(items)
        with torch.inference_mode():
            for capacity, group in buckets.items():
                block = max(1, (96 * a.WIDTH) // capacity)
                for start in range(0, len(group), block):
                    batch = group[start : start + block]
                    raw = np.zeros((len(batch), a.HEIGHT, capacity), np.uint8)
                    for j, (_, img) in enumerate(batch):
                        raw[j, :, : img.shape[1]] = img
                    # Use the deployed student alone. Resolve even close frame choices in FP32.
                    tensor = torch.from_numpy(raw).to(self.device)
                    scores = self.network(tensor)
                    if not torch.isfinite(scores).all():
                        raise FloatingPointError("Nonfinite optical score")
                    classes = scores.argmax(-1).to(torch.uint8).cpu().numpy()
                    for (idx, _), v in zip(batch, classes, strict=True):
                        labels[idx] = v
        return labels

    def read(self, images):
        """Read ordered panel rasters. Splitting and recognition are independent of the question."""
        scans = []
        jobs = []
        for image in images:
            rects = intervals(image)
            if len(jobs) + len(rects) > MAX_ROWS:
                raise ValueError("Use fewer text lines")
            ink = prepare(image)
            refs = []
            for rect in rects:
                x, y, r, b = rect
                plane, w = a.fit_ink(ink[y:b, x:r], limit=a.BOUND)
                refs.append((rect, len(jobs), w))
                jobs.append((plane, w))
            scans.append((image, ink, refs))
        paths = self._paths(jobs)
        for image, ink, refs in scans:
            lines = []
            bad = None
            for rect, i, w in refs:
                try:
                    cuts = align(paths[i], rect, w, ink)
                except ValueError as error:
                    bad = str(error)
                    cuts = []
                lines.append((rect, cuts))
            if bad is None:
                try:
                    reading = merge(image, ink, [cuts for _, cuts in lines])
                except ValueError as error:
                    bad = str(error)
            yield Block(None if bad else reading, bad, tuple(lines))
