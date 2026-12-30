"""One line model for mixed scripts. Preserve each proposal's original support."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from radial.stream_folio import Folio, Glyph
from . import line_capture as lc, line_alphabet as alphabet, visual_grid as g, article


def align(codes, rect, width, ink, register_ids):
    """Reuse the same optical boundaries after renaming each run.

    Alignment uses only the start and end of a run, the blank flag, geometry
    and observed ink. Alternate two nonblank names so adjacent runs never
    coalesce. Assign the actual decoded cell after finding the seams.
    """
    v = np.asarray(codes)
    if (
        v.ndim != 1
        or v.size == 0
        or not np.issubdtype(v.dtype, np.integer)
        or v.min() < 0
        or v.max() >= len(register_ids)
    ):
        raise ValueError("Invalid optical path")
    changes = np.r_[True, v[1:] != v[:-1]]
    heads = np.flatnonzero(changes & (v != 0))
    proxy = np.where(v == 0, 0, 1 + (np.cumsum(changes) % 2))
    boxes = lc.align(proxy, rect, width, ink)
    return [
        (*box[:4], register_ids[int(v[i])], 0)
        for box, i in zip(boxes, heads, strict=True)
    ]


def merge(image, ink, lines, register, keys):
    out = []
    for row in lines:
        if not row:
            continue
        if out:
            k, j = out[-1][4], row[0][4]
            if 0 < k < 95 and 0 < j < 95:
                if (
                    len(out) > 1
                    and keys[k] == "-"
                    and 0 < out[-2][4] < 95
                    and keys[out[-2][4]].isalpha()
                    and keys[j].islower()
                ):
                    out.pop()
                else:
                    out.append(lc.spacer(ink, out[-1], row[0]))
        out.extend(row)
        if len(out) > lc.LIMIT + 1:
            raise ValueError("This block is too long")
    if not 1 <= len(out) <= lc.LIMIT:
        raise ValueError("Use a readable block up to 4,096 glyphs")
    cells = tuple(
        register[k] if k >= 0 else Glyph.from_image(image.crop((x, y, r, b)))
        for x, y, r, b, k, _ in out
    )
    return article.Reading(Folio(cells), image, np.asarray(out, dtype="<i4"))


class Camera:
    def __init__(self, network, device, release, grid):
        self.network, self.device, self.release = network, str(device), release
        order = sorted(
            (i for i, glyph in enumerate(grid.glyphs) if glyph is not None),
            key=lambda k: grid.keys[k] != " ",
        )
        ids = {k: i for i, k in enumerate(order)}
        self.register_ids = tuple(ids.get(k, -1) for k in range(len(grid.glyphs)))
        self.register = tuple(grid.glyphs[k] for k in order)
        self.keys = tuple(grid.keys[k] for k in order)
        if self.keys[0] != " " or self.register_ids[grid.escape] != -1:
            raise ValueError("Invalid alphabet")

    @classmethod
    def load(cls, path, sha, arm, grid_path, grid_sha, device="cpu"):
        import torch
        from safetensors.torch import load
        from .paired_type import Eye

        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != sha:
            raise ValueError("Wrong imager")
        grid = g.Grid.load(grid_path, grid_sha)
        net = Eye(arm)
        net.load_state_dict(load(raw), strict=True)
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("Nonfinite imager")
        net.requires_grad_(False).eval().to(
            device=device, memory_format=torch.channels_last
        )
        return cls(net, device, sha, grid)

    def _paths(self, planes):
        import torch

        buckets = defaultdict(list)
        for i, plane in enumerate(planes):
            capacity = max(alphabet.WIDTH, ((plane.shape[1] + 255) // 256) * 256)
            buckets[capacity].append((i, plane))
        labels = [None] * len(planes)
        with torch.inference_mode():
            for capacity, group in buckets.items():
                step = max(1, 96 * alphabet.WIDTH // capacity)
                for i in range(0, len(group), step):
                    batch = group[i : i + step]
                    x = np.zeros((len(batch), alphabet.HEIGHT, capacity), np.uint8)
                    for j, (_, z) in enumerate(batch):
                        x[j, :, : z.shape[1]] = z
                    scores, codes = self.network(torch.from_numpy(x).to(self.device))
                    if not torch.isfinite(scores).all():
                        raise ArithmeticError("Nonfinite CTC frame")
                    physical = codes.to(torch.int16).cpu().numpy()
                    for (index, _), v in zip(batch, physical, strict=True):
                        labels[index] = v
        return labels

    def read(self, images):
        scans = []
        jobs = []
        for image in images:
            ink = lc.prepare(image)
            rects = lc.intervals(image)
            if len(jobs) + len(rects) > lc.MAX_ROWS:
                raise ValueError("Use fewer text lines")
            refs = []
            for rect in rects:
                x, y, r, b = rect
                plane, w = alphabet.fit_ink(ink[y:b, x:r], limit=alphabet.BOUND)
                refs.append((rect, len(jobs), w))
                jobs.append(plane)
            scans.append((image, ink, refs))
        paths = self._paths(jobs)
        for image, ink, refs in scans:
            lines = []
            try:
                for rect, i, w in refs:
                    cuts = align(paths[i], rect, w, ink, self.register_ids)
                    lines.append((rect, cuts))
                reading = merge(
                    image, ink, (v for _, v in lines), self.register, self.keys
                )
            except ValueError as exc:
                yield lc.Block(None, str(exc), tuple(lines))
            else:
                yield lc.Block(reading, None, tuple(lines))
