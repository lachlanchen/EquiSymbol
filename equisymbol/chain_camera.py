"""Resolve whole runs of visual locations while keeping the photographed ink.

The sensor calls exactly the original optical network and records the
conditional scales it already uses. Backtracking never changes a boundary.
"""

from __future__ import annotations
from collections import defaultdict, Counter
from time import perf_counter
import numpy as np
import torch
from . import paired_capture as pc, paired_type as optics, visual_grid as grid
from .reading_chain import read_line

MODES = ("local", "forward", "backward")


class _Capture:
    """Observe the exact conditional row and column scores at the joint choice."""

    arm = "pair"
    scales = None

    def __init__(self, law):
        if law.arm != "pair":
            raise ValueError("A Cartesian imager is required")
        self.law = law

    def axes(self, x):
        if self.scales is not None:
            raise ArithmeticError("Expected one conditional read")
        self.scales = self.law.axes(x)
        return self.scales


def segments(path, axes):
    """One address per nonblank run. Keep blank-separated repetitions."""
    path = np.asarray(path)
    if path.ndim != 1 or path.size == 0:
        raise ValueError("An optical path is required")
    indices = np.flatnonzero(np.r_[True, path[1:] != path[:-1]])
    take = path[indices] != 0
    lens = np.diff(np.r_[indices, len(path)])[take, None]
    labels = path[indices[take]].astype(np.int32)

    def means(a):
        if a.ndim != 2 or a.shape[0] != len(path):
            raise ValueError("Inconsistent conditional frames")
        return np.add.reduceat(a, indices, axis=0, dtype=np.float64)[take] / lens

    return labels, tuple(means(a) for a in axes)


@torch.inference_mode()
def frames(eye, batch):
    """Use only values observed on the path. Never request a second optical pass."""
    p, h = eye.read(batch)
    law = _Capture(eye.refine)
    val, codes = optics.joint_choice(p, h, law)
    if not torch.isfinite(val).all():
        raise ArithmeticError("Nonfinite optical evidence")
    raw = codes.cpu().numpy().astype(np.int16)
    selected = (p[..., grid.EXT] > p[..., : grid.EXT].amax(-1)).cpu().numpy()
    if np.any((raw >= grid.EXT) & ~selected):
        raise ArithmeticError("Missing optical coordinates")
    if bool(selected.any()) != (law.scales is not None):
        raise ArithmeticError("Wrong conditional read mask")
    coords = []
    for k, n in enumerate((grid.ROWS, grid.COLS)):
        x = np.zeros((*raw.shape, n), np.float32)
        if law.scales is not None:
            x[selected] = law.scales[k].cpu().numpy()
        coords.append(x)
    return raw, coords


class Camera:
    """Optional CPU camera with directed adjacency on fixed input sites."""

    def __init__(self, camera, links, mode="forward"):
        if (
            camera.device != "cpu"
            or mode not in MODES
            or links.size != grid.N
            or len(camera.register_ids) != grid.SIZE
        ):
            raise ValueError("Mismatched camera or address scheme")
        self.hole = camera.register_ids.index(-1, grid.EXT)
        if camera.register_ids[grid.EXT :].count(-1) != 1:
            raise ValueError("Expected exactly one unknown grid address")
        self.camera = camera
        self.register = camera.register
        self.links = links
        self.mode = mode

    def analyze(self, path, axes, modes, stats):
        labels, (x, y) = segments(path, axes)
        return read_line(labels, x, y, grid.EXT, self.hole, self.links, modes, stats)

    def _detect(self, planes, modes, stats):
        camera = self.camera
        groups = defaultdict(list)
        for j, plane in enumerate(planes):
            n = max(pc.alphabet.WIDTH, ((plane.shape[1] + 255) // 256) * 256)
            groups[n].append((j, plane))
        result = [None] * len(planes)
        for n, group in groups.items():
            step = max(1, 96 * pc.alphabet.WIDTH // n)
            for n0 in range(0, len(group), step):
                sample = group[n0 : n0 + step]
                pixels = np.zeros((len(sample), pc.alphabet.HEIGHT, n), np.uint8)
                for i, (_, z) in enumerate(sample):
                    pixels[i, :, : z.shape[1]] = z
                start = perf_counter()
                codes, scores = frames(camera.network, torch.from_numpy(pixels))
                stats["scan_seconds"] += perf_counter() - start
                for i, (offset, _) in enumerate(sample):
                    start = perf_counter()
                    path = codes[i]
                    readings = self.analyze(path, [a[i] for a in scores], modes, stats)
                    stats["solve_seconds"] += perf_counter() - start
                    result[offset] = path, readings
        return result

    def variants(self, images, modes=MODES, stats=None):
        if not modes or set(modes) - set(MODES) or len(set(modes)) != len(modes):
            raise ValueError("Unknown or repeated reading order")
        camera = self.camera
        scans = []
        planes = []
        tally = stats if stats is not None else Counter()
        for image in images:
            ink = pc.lc.prepare(image)
            rects = pc.lc.intervals(image)
            if len(planes) + len(rects) > pc.lc.MAX_ROWS:
                raise ValueError("Use fewer text lines")
            refs = []
            for rect in rects:
                x, y, r, b = rect
                plane, w = pc.alphabet.fit_ink(ink[y:b, x:r], limit=pc.alphabet.BOUND)
                refs.append((rect, len(planes), w))
                planes.append(plane)
            scans.append((image, ink, refs))
        paths = self._detect(planes, modes, tally)
        for image, ink, refs in scans:
            lines = {mode: [] for mode in modes}
            try:
                for rect, i, w in refs:
                    path, readings = paths[i]
                    cuts = pc.align(path, rect, w, ink, camera.register_ids)
                    for mode, ids in readings.items():
                        boxes = [
                            (*box[:4], camera.register_ids[int(v)], box[5])
                            for box, v in zip(cuts, ids, strict=True)
                        ]
                        lines[mode].append((rect, boxes))
                out = {}
                for name, rows in lines.items():
                    reading = pc.merge(
                        image, ink, (v for _, v in rows), camera.register, camera.keys
                    )
                    out[name] = pc.lc.Block(reading, None, tuple(rows))
            except ValueError as ex:
                out = {m: pc.lc.Block(None, str(ex), tuple(lines[m])) for m in modes}
            yield out

    def read(self, images):
        for result in self.variants(images, modes=(self.mode,)):
            yield result[self.mode]
