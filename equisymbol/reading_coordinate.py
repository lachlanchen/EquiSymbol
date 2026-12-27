"""Read a whole page in learned units of printed marks.

Density is predicted on the short, normalized view. Every returned letter is a
crop of the original image. We do not synthesize a replacement if an image
does not correspond to a known character.
"""

import numpy as np
import torch

from .ink_span import camera
from .camera_intervals import Model as Point, draw, recut


def crossings(masses):
    """Interpolate half-levels in (left, right] with ties going to the left.

    Return the first bin at that level and the centre in input columns.
    A unit mass in a bin of four samples crosses one level at most.
    """
    m = np.asarray(masses, dtype=np.float64)
    if m.ndim != 1 or not np.all((0 <= m) & (m <= 1)):
        raise ValueError("Expected one finite probability per bin")
    prefix = m.cumsum()
    levels = np.arange(len(m), dtype=np.float64) + 0.5
    slots = np.searchsorted(
        prefix,
        levels[: np.searchsorted(levels, prefix[-1] if len(m) else 0.0, side="right")],
        side="left",
    )
    if not len(slots):
        return slots, np.empty(0, dtype=np.float64)
    # Subtract the previous cumulative sum. Avoid an extrapolation across
    # the right edge when a prefix is exactly or nearly at a half-level.
    previous = np.concatenate(([0.0], prefix))[slots]
    width = prefix[slots] - previous
    if np.any(width <= 0) or np.any(np.diff(slots) <= 0):
        raise ArithmeticError("Invalid mass partition")
    return slots, 4 * (slots + (levels[: len(slots)] - previous) / width)


def geometry(net, image, auto):
    plane = camera.gray(image)
    rows = (
        camera.auto_lines(plane)
        if auto
        else [
            (row, 32 * i, 32 * (i + 1), 1.0)
            for i, row in enumerate(camera.line_array(plane))
        ]
    )
    if not rows:
        return [], None
    w = max(row.shape[1] for row, *_ in rows)
    if w * len(rows) > 384000:
        raise ValueError("Split the page into shorter questions")
    boxes = []
    queries = []
    for k in range(0, len(rows), 32):
        batch = rows[k : k + 32]
        strip = np.zeros((len(batch), 32, w), dtype=np.uint8)
        for i, (row, *_) in enumerate(batch):
            strip[i, :, : row.shape[1]] = row
        z, v = net.eye(torch.from_numpy(strip).to(net.eye.basis.device))
        props = (
            torch.stack([z[..., 0].sigmoid(), z[..., 5:].argmax(-1) + 1], dim=-1)
            .cpu()
            .numpy()
        )
        indices = []
        for i, (row, y, h, ratio) in enumerate(batch):
            bins, locations = crossings(props[i, : row.shape[1] // 4, 0])
            if not len(bins):
                continue
            centers = np.minimum(np.floor(locations + 0.5), row.shape[1] - 1).astype(
                np.int64
            )
            cuts = camera.split_line(row, centers, props[i, bins, 1].astype(np.int64))
            if not cuts:
                continue
            for index, (a, b) in zip(bins, cuts, strict=True):
                x = min(image.width - 1, round(a * ratio))
                boxes.append((x, y, min(image.width, max(x + 1, round(b * ratio))), h))
                indices.append(i * (w // 4) + int(index))
        if len(boxes) > 8192:
            raise ValueError("More than 8192 detected marks")
        if indices:
            queries.append(
                v.flatten(0, 1).index_select(0, torch.tensor(indices, device=v.device))
            )
    return boxes, torch.cat(queries) if queries else None


def scan(net, image, auto=False, hard=False):
    boxes, query = geometry(net.optical, image, auto)
    directions = net.language.directions
    eye = net.optical.eye
    if query is None:
        return camera.Sequence([], directions[:0], eye.basis[:0], [])
    semantic, visible, reliability = [], [], []
    keys = eye.keys()
    for v in query.split(512):
        prob = eye.read(v, hard)
        semantic.append(prob @ directions)
        visible.append(prob @ keys)
        reliability.append(prob.amax(-1))
    stream = camera.Sequence(
        boxes,
        torch.cat(semantic),
        torch.cat(visible),
        torch.cat(reliability).cpu().tolist(),
    )
    return recut(image, stream) if auto else stream


class Count(Point):
    """Same encoder and reader as Point with half-level addressing."""

    @torch.inference_mode()
    def read(self, image, question=None, *, auto=False, hard=False):
        a, b = (auto, auto) if isinstance(auto, bool) else auto
        page = scan(self, image, a, hard)
        if question is None:
            p, q, cuts = camera.separate(self.optical, page)
        else:
            p, q, cuts = page, scan(self, question, b, hard), None
        return draw(self, image, p, q, cuts)
