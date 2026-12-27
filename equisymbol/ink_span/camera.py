"""Unsegmented image -> posterior sequence and reversible source addresses."""

from dataclasses import dataclass
import numpy as np
from PIL import Image
import torch
from .interval import partition


def gray(picture):
    if (
        not isinstance(picture, Image.Image)
        or max(picture.size) > 16384
        or picture.width * picture.height > 32_000_000
    ):
        raise ValueError("Use a bounded image")
    if "A" in picture.getbands() or "transparency" in picture.info:
        bg = Image.new("RGBA", picture.size, "white")
        bg.alpha_composite(picture.convert("RGBA"))
        picture = bg
    return picture.convert("L")


def line_array(g):
    if not g.width or not g.height or g.height % 32 or g.width % 4:
        raise ValueError(
            "The standard form has 32-pixel rows and a four-pixel width stride"
        )
    return np.ascontiguousarray(255 - np.asarray(g).reshape(-1, 32, g.width))


def auto_lines(g):
    """Estimate horizontal baselines and leading from dark rows of one column.

    Retain the original row boundaries. Use each standardised strip only
    for detection. A stroke spanning multiple lines can merge lines.
    """
    plane = np.asarray(g)
    y = np.flatnonzero(np.any(plane < 168, axis=1))
    if not len(y):
        return []
    pieces = np.split(y, np.flatnonzero(np.diff(y) > 1) + 1)
    estimate = max(4, int(np.percentile([p[-1] - p[0] + 1 for p in pieces], 80)))
    groups = []
    for piece in pieces:
        a, b = int(piece[0]), int(piece[-1] + 1)
        if (
            groups
            and b - groups[-1][0] <= estimate * 1.04
            and a - groups[-1][1] < estimate * 0.3
        ):
            a = groups.pop()[0]
        groups.append((a, b))
    bounds = (
        [0] + [(b + c) // 2 for (_, b), (c, _) in zip(groups, groups[1:])] + [g.height]
    )
    out = []
    for i, (top, bottom) in enumerate(groups):
        span = bottom - top
        pitch = round(max(estimate, span) * 32 / 24)
        if pitch > 4096 or len(groups) > 256:
            raise ValueError("Use a shorter, horizontal text page")
        y = round((top + bottom - pitch) / 2)
        active = g.crop((0, top, g.width, bottom))
        strip = Image.new("L", (g.width, pitch), 255)
        strip.paste(active, (0, top - y))
        width = max(4, round(g.width * 32 / pitch))
        if width > 16384:
            raise ValueError("Use narrower columns")
        strip = strip.resize((width, 32), Image.Resampling.LANCZOS)
        dst = Image.new("L", ((width + 3) // 4 * 4, 32), 255)
        dst.paste(strip)
        # Preserve dark and antialiased rows in the cut from the original.
        out.append(
            (
                line_array(dst)[0],
                max(bounds[i], y),
                min(bounds[i + 1], y + pitch),
                g.width / width,
            )
        )
    return out


def split_line(ink, centers, widths):
    """Partition a row, favouring a low-ink seam near the two predicted edges.

    A cut x is between columns x-1 and x. Each returned box includes its
    proposed centre even if the two estimated widths overlap. A width alone
    never discards a mark. For a fixed set of centres the cuts are independent.
    """
    peaks = np.asarray(centers, dtype=np.int64)
    widths = np.asarray(widths, dtype=np.int64)
    if not len(peaks):
        return []
    n = ink.shape[1]
    if not (
        np.all(np.diff(peaks) > 0)
        and 0 <= peaks[0]
        and peaks[-1] < n
        and len(peaks) == len(widths)
    ):
        raise ValueError("Invalid optical peaks")
    left = peaks - widths // 2
    right = left + widths
    column = np.max(ink, axis=0)
    dark = np.flatnonzero(column)
    if not len(dark):
        return []
    # Do not make the first and last mark enclose the page margins.
    first = min(int(dark[0]), int(peaks[0]))
    last = max(int(dark[-1]) + 1, int(peaks[-1]) + 1)
    borders = [first]
    if len(peaks) > 1:
        cross = np.minimum(ink[:, :-1], ink[:, 1:]).sum(0, dtype=np.int64)
        x = np.arange(1, n, dtype=np.int64)
        owner = np.searchsorted(peaks, x) - 1
        inside = (owner >= 0) & (owner < len(peaks) - 1)
        i = owner[inside]
        x = x[inside]
        # Minimum crossings for each gap, breaking ties by distance and x.
        distance = abs(2 * x - (right[i] + left[i + 1]))
        middle = np.maximum(abs(x - peaks[i]), abs(x - peaks[i + 1]))
        cost = ((cross[inside] * (4 * n + 128) + distance) * (n + 1) + middle) * (
            n + 1
        ) + x
        best = np.full(len(peaks) - 1, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(best, i, cost)
        borders.extend((best % (n + 1)).tolist())
    borders.append(last)
    # Trim entirely white flanks within each box. Never trim intervening ink.
    result = []
    for a, b in zip(borders, borders[1:]):
        u, v = np.searchsorted(dark, [a, b])
        result.append((int(dark[u]), int(dark[v - 1]) + 1) if v > u else (a, b))
    return result


@dataclass
class Sequence:
    boxes: list
    vectors: torch.Tensor
    layout: torch.Tensor
    reliability: list

    def subset(self, i, j):
        return Sequence(
            self.boxes[i:j], self.vectors[i:j], self.layout[i:j], self.reliability[i:j]
        )

    def __len__(self):
        return len(self.boxes)


def separate(net, row):
    if len(row) == 0:
        return row, row, (0,) * 6
    z = net.regions(row.layout[None])[0]
    cuts, _ = partition(z.float().cpu().numpy())
    return row.subset(*cuts[1:3]), row.subset(*cuts[3:5]), cuts


def geometry(net, image, auto):
    g = gray(image)
    if auto:
        rows = auto_lines(g)
    else:
        rows = [(row, i * 32, i * 32 + 32, 1.0) for i, row in enumerate(line_array(g))]
    if not rows:
        return [], None
    w = max(v[0].shape[-1] for v in rows)
    if len(rows) * w > 384000:
        raise ValueError("Split the page into shorter questions")
    inp = np.zeros((len(rows), 32, w), np.uint8)
    for i, (r, *_) in enumerate(rows):
        inp[i, :, : r.shape[1]] = r
    boxes = []
    queries = []
    for i in range(0, len(rows), 32):
        lines = inp[i : i + 32]
        grid, vecs = net.eye(torch.from_numpy(lines).to(net.eye.basis.device))
        ri, ci = torch.where(grid[..., 0] >= 0)
        z = grid[ri, ci]
        xy = torch.stack(
            [ri, 4 * ci + z[:, 1:5].argmax(1), 1 + z[:, 5:].argmax(1)], dim=1
        )
        coords = xy.cpu().numpy()
        if not len(coords):
            continue
        chosen = []
        for j in np.unique(coords[:, 0]):
            r, top, bottom, scale = rows[i + j]
            points = np.flatnonzero((coords[:, 0] == j) & (coords[:, 1] < r.shape[-1]))
            cuts = split_line(r, coords[points, 1], coords[points, 2])
            if not cuts:
                continue
            for k, (a, b) in zip(points, cuts, strict=True):
                start = min(image.width - 1, round(a * scale))
                end = min(image.width, max(start + 1, round(b * scale)))
                boxes.append((start, top, end, bottom))
                chosen.append(k)
        if chosen:
            queries.append(vecs[ri, ci][chosen])
        if len(boxes) > 8192:
            raise ValueError("More than 8192 detected marks")
    return boxes, torch.cat(queries) if queries else None


@torch.inference_mode()
def scan(net, directions, image, *, auto=False, hard=False):
    boxes, query = geometry(net, image, auto)
    if query is None:
        return Sequence([], directions[:0], net.eye.basis[:0], [])
    semantic = []
    visible = []
    scores = []
    keys = net.eye.keys()
    for x in query.split(512):
        prob = net.eye.read(x, hard)
        semantic.append(prob @ directions)
        visible.append(prob @ keys)
        scores.append(prob.amax(1))
    return Sequence(
        boxes, torch.cat(semantic), torch.cat(visible), torch.cat(scores).cpu().tolist()
    )
